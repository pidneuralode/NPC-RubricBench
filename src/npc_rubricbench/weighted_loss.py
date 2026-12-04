"""Add cross-entropy over the supervised outcome value using Liger's fused projection."""

import torch
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from .records import SCORE_FACTORS


def outcome_patterns(tokenizer):
    prefix = '{"outcome":"'
    patterns = {}
    for label in SCORE_FACTORS:
        text = prefix + label + '","explanation":""}'
        tokens = tokenizer.encode(text, add_special_tokens=False)
        start, stop = len(prefix), len(prefix) + len(label)
        value = [i for i, (left, right) in enumerate(tokens.offsets) if left < stop and right > start]
        if (
            not value
            or tokens.offsets[value[0]][0] != start
            or tokens.offsets[value[-1]][1] != stop
            or tokens.offsets[value[-1] + 1] != (stop, stop + 3)
        ):
            raise ValueError("tokenizer does not delimit the outcome value in canonical JSON")
        pattern = tuple(tokens.ids[: value[-1] + 2])
        if pattern in patterns:
            raise ValueError("ambiguous outcome token sequence")
        patterns[pattern] = slice(value[0], value[-1] + 1)
    return patterns


class OutcomeLoss:
    def __init__(self, alpha, tokenizer):
        self.alpha = alpha
        self.patterns = outcome_patterns(tokenizer)
        self.head_length = max(map(len, self.patterns))
        self.calls = 0

    def __call__(
        self,
        hidden_states,
        lm_head_weight,
        labels,
        hidden_size,
        num_items_in_batch=None,
        ignore_index=-100,
        shift_labels=None,
        final_logit_softcapping=None,
        return_token_accuracy=False,
        return_predicted_tokens=False,
        **kwargs,
    ):
        if (
            hidden_states.ndim != 3
            or hidden_states.size(0) != 1
            or hidden_states.size(-1) != hidden_size
        ):
            raise ValueError("outcome loss requires one physical sequence per rank")
        if num_items_in_batch is not None or return_token_accuracy or return_predicted_tokens:
            raise ValueError("outcome loss requires per-answer normalization")
        targets = (
            torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
            if shift_labels is None
            else shift_labels
        )
        if targets.shape != hidden_states.shape[:2]:
            raise ValueError("prediction and target shapes differ")
        positions = torch.nonzero(targets[0] != ignore_index).flatten()
        answers = targets[0].index_select(0, positions)
        head = answers[: self.head_length].tolist()
        spans = [span for value, span in self.patterns.items() if tuple(head[: len(value)]) == value]
        if len(spans) != 1:
            raise ValueError("supervised tokens do not begin with a single known outcome")
        active = hidden_states[0].index_select(0, positions).contiguous()
        token_loss = liger_fused_linear_cross_entropy(
            active,
            lm_head_weight,
            answers,
            reduction="none",
            ignore_index=ignore_index,
            softcap=final_logit_softcapping,
        ).float()
        self.calls += 1
        return (1 - self.alpha) * token_loss.mean() + self.alpha * token_loss[spans[0]].mean()


def install(alpha, tokenizer):
    from liger_kernel.transformers.model import qwen3_5

    if not hasattr(qwen3_5, "LigerForCausalLMLoss"):
        raise ValueError("this Liger Kernel build lacks the Qwen loss hook")
    loss = OutcomeLoss(alpha, tokenizer)
    qwen3_5.LigerForCausalLMLoss = loss
    return loss
