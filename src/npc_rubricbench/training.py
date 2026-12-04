"""Assemble one-turn SFT supervision and launch LLaMA-Factory."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import atomic_text, write_json
from .prompting import judge_prompt, judge_token_ids, response_view, template
from .records import (
    SCORE_FACTORS,
    canonical,
    decision,
    digest,
    rows,
    rubric_contract,
    text_value,
)


def _messages(row, prompt):
    if "messages" in row:
        messages = row["messages"]
        if (
            not isinstance(messages, list)
            or len(messages) != 2
            or any(not isinstance(m, dict) for m in messages)
            or [m.get("role") for m in messages] != ["user", "assistant"]
        ):
            raise ValueError("expected one user message and one assistant message")
        user = text_value(messages[0], "content")
        output = decision(text_value(messages[1], "content"), SCORE_FACTORS)
    else:
        case = {field: text_value(row, field) for field in ("visible_context", "question")}
        item = rubric_contract(row.get("rubric_item"))
        text_value(row, "model_response")
        view, _ = response_view(row)
        response_id = row.get("response_key", digest(row["model_response"]))
        rubric_hash = row["rubric_item"].get("rubric_hash", digest(canonical(item)))
        user = judge_prompt(prompt, case, item, view, response_id, rubric_hash)
        output = decision(
            canonical({"outcome": row.get("outcome"), "explanation": row.get("explanation")}),
            item["allowed_outcomes"],
        )
    if any(tag in output["explanation"] for tag in ("<think>", "</think>")):
        raise ValueError("assistant target contains a thinking transport marker")
    # The auxiliary loss depends on the outcome occupying the first JSON field.
    body = json.dumps(
        {"outcome": output["outcome"], "explanation": output["explanation"]},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return [{"role": "user", "content": user}, {"role": "assistant", "content": body}]


def prepare_sft(args):
    output = Path(args.output)
    if output.exists():
        raise ValueError("choose a new output directory for prepared training data")
    prompt = template("judge")
    count = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sft-", dir=output.parent) as scratch:
        dataset = Path(scratch) / "dataset"
        dataset.mkdir(mode=0o700)
        with atomic_text(dataset / "train.jsonl") as target:
            for count, row in enumerate(rows(args.input), 1):
                try:
                    target.write(canonical({"messages": _messages(row, prompt)}) + "\n")
                except ValueError as error:
                    raise ValueError(f"{args.input}:{count}: {error}") from error
            if not count:
                raise ValueError("no SFT records")
        write_json(
            dataset / "dataset_info.json",
            {
                "judge": {
                    "file_name": "train.jsonl",
                    "formatting": "sharegpt",
                    "columns": {"messages": "messages"},
                    "tags": {
                        "role_tag": "role",
                        "content_tag": "content",
                        "user_tag": "user",
                        "assistant_tag": "assistant",
                    },
                },
            },
        )
        dataset.rename(output)
    return {"rows": count, "dataset_dir": str(output)}


def _config(args):
    import yaml

    with args.config.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    overrides = {"dataset_dir": args.data, "model_name_or_path": args.model, "output_dir": args.output}
    config.update({key: str(value) for key, value in overrides.items() if value is not None})
    if (
        config.get("stage") != "sft"
        or config.get("finetuning_type") != "full"
        or config.get("template") != "qwen3_6"
        or config.get("enable_thinking") is not False
        or config.get("train_on_prompt") is not False
        or config.get("packing") is not False
        or config.get("per_device_train_batch_size") != 1
        or not config.get("enable_liger_kernel")
        or config.get("dataset") != "judge"
    ):
        raise ValueError("this recipe requires full qwen3_6 SFT with masked prompts and one row per GPU")
    if not 0 <= args.alpha <= 1:
        raise ValueError("alpha must be between zero and one")
    return config


def _check_data(config):
    from tokenizers import Tokenizer

    model = config["model_name_or_path"]
    file = Path(model) / "tokenizer.json"
    if not file.is_file():
        if Path(model).is_dir():
            raise ValueError("local checkpoint does not contain tokenizer.json")
        from huggingface_hub import hf_hub_download

        file = hf_hub_download(model, filename="tokenizer.json")
    tokenizer = Tokenizer.from_file(str(file))
    maximum = count = 0
    data = Path(config["dataset_dir"]) / "train.jsonl"
    for count, row in enumerate(rows(data), 1):
        user, assistant = _messages(row, "")
        if assistant["content"] != row["messages"][1]["content"]:
            raise ValueError(f"{data}:{count}: assistant JSON requires prepare-sft")
        prefix = judge_token_ids(tokenizer, user["content"])
        target = tokenizer.encode(assistant["content"] + "<|im_end|>\n", add_special_tokens=False).ids
        length = len(prefix) + len(target)
        if length > config["cutoff_len"]:
            raise ValueError(f"{data}:{count}: {length} tokens exceed cutoff_len")
        maximum = max(maximum, length)
    if not count:
        raise ValueError("empty training set")
    return tokenizer, {"rows": count, "max_tokens": maximum}


def train(args):
    config = _config(args)
    tokenizer, receipt = _check_data(config)
    receipt.update(alpha=args.alpha, world_size=int(os.environ.get("WORLD_SIZE", "1")))
    receipt["effective_batch"] = receipt["world_size"] * config["gradient_accumulation_steps"]
    if args.check_only:
        return receipt

    import torch
    from llamafactory.train.sft import workflow
    from llamafactory.train.tuner import run_exp
    from transformers import TrainerCallback

    if not torch.cuda.is_available():
        raise ValueError("training requires a CUDA environment")
    loss = None
    if args.alpha:
        from .weighted_loss import install

        loss = install(args.alpha, tokenizer)

    class PerAnswerTrainer(workflow.CustomSeq2SeqTrainer):
        def __init__(self, *trainer_args, **trainer_kwargs):
            super().__init__(*trainer_args, **trainer_kwargs)
            self.model_accepts_loss_kwargs = False
            self.args.average_tokens_across_devices = False

    class VerifyLoss(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if loss is not None and not loss.calls:
                raise RuntimeError("outcome loss hook was not invoked by the model")

    workflow.CustomSeq2SeqTrainer = PerAnswerTrainer
    run_exp(args=config, callbacks=[VerifyLoss()])
    return receipt
