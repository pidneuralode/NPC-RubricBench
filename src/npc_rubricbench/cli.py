"""Command-line entry points for the benchmark and its judge."""

import argparse
import json
import sys
from pathlib import Path

from . import evaluation, merge, scoring, training
from .records import DIMENSIONS


def _case_arguments(command):
    command.add_argument(
        "--cases",
        type=Path,
        nargs="+",
        required=True,
        metavar="FILE",
        help="case JSONL or an evaluation package JSON",
    )


def _scope_arguments(command, *, required):
    _case_arguments(command)
    command.add_argument("--responses", type=Path, required=required, metavar="JSONL")
    command.add_argument("--candidate", action="append", default=[], help="keep a candidate model ID")
    command.add_argument("--dimension", nargs="+", choices=DIMENSIONS, default=list(DIMENSIONS))


def _inference_arguments(command, batch):
    command.add_argument(
        "--model", required=True, help="local checkpoint path or an explicitly configured API model"
    )
    command.add_argument(
        "--output", type=Path, required=True, help="dedicated run directory for saving and resuming"
    )
    command.add_argument("--tensor-parallel", type=_positive, default=2)
    command.add_argument("--batch-size", type=_positive, default=batch)
    command.add_argument("--context", type=_positive, default=65536)
    command.add_argument("--token-budget", type=_positive, default=32768)
    command.add_argument("--seed", type=int, default=20261119)


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser():
    root = argparse.ArgumentParser(prog="npc-rubricbench", description=__doc__)
    commands = root.add_subparsers(required=True, metavar="COMMAND")

    validate = commands.add_parser(
        "validate", help="check private cases and optional imported responses"
    )
    _scope_arguments(validate, required=False)
    validate.set_defaults(handler=evaluation.validate)

    generate = commands.add_parser(
        "generate", help="generate candidate replies for the supplied text cases"
    )
    _case_arguments(generate)
    _inference_arguments(generate, batch=32)
    generate.add_argument("--model-id", required=True, help="candidate ID stored in the response file")
    generate.add_argument("--api-base", help="opt into an OpenAI-compatible chat endpoint")
    generate.add_argument(
        "--api-token-parameter",
        choices=("max_completion_tokens", "max_tokens"),
        default="max_completion_tokens",
    )
    generate.add_argument("--concurrency", type=_positive, default=8, help="API requests in flight")
    generate.set_defaults(handler=evaluation.generate)

    judge = commands.add_parser("judge", help="apply one judge decision to each response and criterion")
    _scope_arguments(judge, required=True)
    _inference_arguments(judge, batch=500)
    judge.add_argument("--without-guidance", action="store_true", help="run a guidance ablation")
    judge.set_defaults(handler=evaluation.judge)

    score = commands.add_parser("score", help="compute benchmark dimension scores and failure rates")
    score.add_argument("--judgments", type=Path, required=True, help="completed judge run directory")
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(handler=scoring.score)

    agree = commands.add_parser("agreement", help="compute exact paired agreement with one expert")
    agree.add_argument("--judgments", type=Path, required=True, help="completed judge run directory")
    agree.add_argument("--reference", type=Path, required=True, metavar="JSONL")
    agree.set_defaults(handler=scoring.agreement)

    prepare = commands.add_parser(
        "prepare-sft", help="validate supervision and prepare a ShareGPT dataset"
    )
    prepare.add_argument("--input", type=Path, required=True, metavar="JSONL")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.set_defaults(handler=training.prepare_sft)

    train = commands.add_parser("train", help="launch full SFT, optionally with a weighted outcome loss")
    train.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    train.add_argument("--data", type=Path, help="override the prepared dataset directory")
    train.add_argument("--model", help="override the base checkpoint")
    train.add_argument("--output", type=Path, help="override the training output directory")
    train.add_argument("--alpha", type=float, default=0, help="outcome-only cross-entropy weight")
    train.add_argument(
        "--check-only", action="store_true", help="validate supervision and lengths on CPU"
    )
    train.set_defaults(handler=training.train)

    blend = commands.add_parser(
        "merge", help="interpolate the weights of two compatible full checkpoints"
    )
    blend.add_argument("--left", type=Path, required=True)
    blend.add_argument("--right", type=Path, required=True)
    blend.add_argument("--right-share", type=float, default=0.5)
    blend.add_argument("--output", type=Path, required=True)
    blend.set_defaults(handler=merge.merge)
    return root


def main(argv=None):
    arguments = parser().parse_args(argv)
    try:
        result = arguments.handler(arguments)
    except (KeyError, ValueError, OSError, ImportError, RuntimeError) as error:
        print(f"npc-rubricbench: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0
