"""Keep prompt rendering and the judge's native Qwen formatting in one place."""

import re
from pathlib import Path

from .records import canonical, digest

_TAG = re.compile(r"</?think>")
_CLOSING_ONLY = {
    "qwen3_6_27b_think",
    "baichuan_m2_32b",
    "qwen3_30b_a3b_thinking_2507",
    "qwen3_4b_thinking_2507",
    "qwen3_5_35b_a3b_think",
    "qwen3_8_27b_think",
    "qwen3_vl_30b_a3b_thinking",
    "qwen3_vl_8b_thinking",
}
_UNCLOSED = {"baichuan_m2_32b", "fleming_r1_32b", "healthgpt_pro_4b", "healthgpt_pro_8b", "qwen3_8b"}


def template(name):
    return Path(__file__).with_name("prompts").joinpath(f"{name}.txt").read_text(encoding="utf-8")


def render(text, **fields):
    return re.sub(r"\{\{(\w+)\}\}", lambda match: fields[match[1]], text)


def response_view(answer):
    """Remove transport markers at verified positions while preserving their contents."""
    raw = answer["model_response"]
    tags = list(_TAG.finditer(raw))
    policy = answer.get("response_transport", "auto")
    if policy not in {"auto", "preserve", "closing_only", "unclosed"}:
        raise ValueError("unsupported response_transport")
    if not tags or policy == "preserve":
        return raw, "original"
    values = [tag[0] for tag in tags]
    model = answer.get("model_id")
    if values == ["</think>"] and (model in _CLOSING_ONLY or policy == "closing_only"):
        kind = "closing_only"
    elif not raw[: tags[0].start()].strip() and values[0] == "<think>":
        if values == ["<think>"] and (model in _UNCLOSED or policy == "unclosed"):
            kind = "unclosed"
        elif len(tags) % 2 == 0 and all(
            tag[0] == ("</think>" if i % 2 else "<think>")
            and (i % 2 or i == 0 or not raw[tags[i - 1].end() : tag.start()].strip())
            for i, tag in enumerate(tags)
        ):
            kind = "paired"
        else:
            return raw, "original"
    else:
        return raw, "original"
    offsets = [
        (0, tags[0].start()),
        *((left.end(), right.start()) for left, right in zip(tags, tags[1:])),
        (tags[-1].end(), len(raw)),
    ]
    cleaned = "".join(raw[start:stop] for start, stop in offsets)
    return (cleaned, kind) if cleaned.strip() else (raw, "original")


def judge_prompt(text, case, item, view, response_id, rubric_hash):
    fields = dict(
        visible_context=case["visible_context"],
        question=case["question"],
        model_response=view,
        rubric_item=canonical(item),
    )
    seed = digest(response_id + rubric_hash)[:24]
    suffix = seed
    index = 0
    while True:
        begin, end = f"BEGIN_MODEL_RESPONSE_{suffix}", f"END_MODEL_RESPONSE_{suffix}"
        if not any(begin in value or end in value for value in fields.values()):
            break
        index += 1
        suffix = f"{seed}_{index}"
    return render(text, **fields, response_begin=begin, response_end=end)


def judge_token_ids(tokenizer, text):
    prefix = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    wrapper = "<think>\n\n</think>\n\n"
    return (
        tokenizer.encode(prefix, add_special_tokens=False).ids
        + tokenizer.encode(wrapper, add_special_tokens=False).ids
    )
