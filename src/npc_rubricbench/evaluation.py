"""Generate or import candidate replies, then evaluate each applicable criterion."""

from collections import Counter
from pathlib import Path

from .artifacts import run_batches
from .inference import APIModel, LocalModel, checkpoint_identity
from .prompting import judge_prompt, judge_token_ids, render, response_view, template
from .records import (
    CASE_FIELDS,
    DIMENSIONS,
    bind_tasks,
    canonical,
    checksum,
    decision,
    digest,
    load_cases,
)

INITIAL_LIMIT = 512
RETRY_LIMIT = 2048
CANDIDATE_LIMIT = 8192


def validate(args):
    cases = load_cases(args.cases)
    summary = {"cases": len(cases)}
    if args.responses is not None:
        counts = Counter()
        previous = None
        for row, _, _, response in bind_tasks(cases, args.responses, args.candidate, args.dimension):
            if row["response_id"] != previous:
                response_view(response)
                previous = row["response_id"]
            counts[row["dimension_code"]] += 1
        if not counts:
            raise ValueError("selection has no judge tasks")
        summary["criteria"] = {dimension: counts[dimension] for dimension in DIMENSIONS}
    return summary


def runtime_binding(args, kind, prompt, paths):
    inputs = [{"path": str(path.resolve()), "sha256": checksum(path)} for path in paths]
    api = kind == "generate" and args.api_base is not None
    settings = {"batch_size": args.batch_size}
    if api:
        model = APIModel(args.model, args.api_base, args.concurrency, args.api_token_parameter)
        settings.update(
            backend="api",
            model=args.model,
            endpoint=model.url,
            concurrency=args.concurrency,
            token_parameter=args.api_token_parameter,
        )
    else:
        settings.update(
            backend="vllm",
            checkpoint=checkpoint_identity(args.model),
            tensor_parallel=args.tensor_parallel,
            context=args.context,
            token_budget=args.token_budget,
            seed=args.seed,
        )
        model = LocalModel(
            args.model,
            tensor_parallel=args.tensor_parallel,
            batch_size=args.batch_size,
            context=args.context,
            token_budget=args.token_budget,
            seed=args.seed,
        )

    def verify():
        if any(checksum(source["path"]) != source["sha256"] for source in inputs):
            raise ValueError("an input file changed during the run")
        if not api and checkpoint_identity(args.model) != settings["checkpoint"]:
            raise ValueError("the checkpoint changed during the run")

    implementation = {file.name: checksum(file) for file in Path(__file__).parent.glob("*.py")}
    binding = {
        "operation": kind,
        "inputs": inputs,
        "prompt_sha256": digest(prompt),
        "settings": settings,
        "implementation_sha256": digest(canonical(implementation)),
    }
    return model, binding, verify


def generate(args):
    prompt = template("candidate")
    model, binding, verify = runtime_binding(args, "generate", prompt, args.cases)
    binding.update(model_id=args.model_id, max_tokens=CANDIDATE_LIMIT)
    cases = load_cases(args.cases)

    def process(chunk):
        prompts = [
            render(prompt, visible_context=case["visible_context"], question=case["question"])
            for _, case in chunk
        ]
        completions = model.chat(prompts, CANDIDATE_LIMIT)
        for (key, _), text, completion in zip(chunk, prompts, completions, strict=True):
            raw = completion["raw_text"]
            yield dict(
                zip(CASE_FIELDS, key, strict=True),
                model_id=args.model_id,
                model_response=raw,
                response_key=digest(canonical([*key, args.model_id])),
                response_hash=digest(raw),
                response_finish_reason=completion["finish_reason"],
                prompt_sha256=digest(text),
                native_output=completion,
            )

    return run_batches(
        args.output, "responses", binding, cases.items(), process, args.batch_size, verify
    )


def judge_batch(chunk, model, prompt, context, allow_guidance):
    requests, indexes, result = [], [], []
    response_id = None
    for binding, case, rubric, answer in chunk:
        if binding["response_id"] != response_id:
            response_id = binding["response_id"]
            raw, policy = response_view(answer)
        row = dict(
            binding,
            response_view_sha256=digest(raw),
            response_view_policy=policy,
            parsed=None,
            error=None,
            native_attempts=[],
        )
        result.append(row)
        if not raw.strip():
            row["error"] = "empty_candidate_response"
            continue
        item = rubric if allow_guidance else {**rubric, "judge_guidance": ""}
        text = judge_prompt(prompt, case, item, raw, binding["response_id"], binding["rubric_hash"])
        token_ids = judge_token_ids(model.tokenizer, text)
        row.update(
            prompt_sha256=digest(text),
            input_token_sha256=digest(canonical(token_ids)),
            prompt_tokens=len(token_ids),
        )
        if len(token_ids) + RETRY_LIMIT > context:
            row["error"] = "context_limit"
            continue
        indexes.append(len(result) - 1)
        requests.append(token_ids)

    if requests:
        first = model.native(requests, INITIAL_LIMIT)
        retries = []
        for index, attempt, request in zip(indexes, first, requests, strict=True):
            result[index]["native_attempts"].append(attempt)
            if attempt["finish_reason"] == "length":
                retries.append((index, request))
        if retries:
            second = model.native([request for _, request in retries], RETRY_LIMIT)
            for (index, _), attempt in zip(retries, second, strict=True):
                result[index]["native_attempts"].append(attempt)

    for row in result:
        if row["native_attempts"]:
            last = row["native_attempts"][-1]
            row.update(raw_text=last["raw_text"], finish_reason=last["finish_reason"])
            if last["finish_reason"] == "stop":
                try:
                    row["parsed"] = decision(last["raw_text"], row["allowed_outcomes"])
                except ValueError as error:
                    row["error"] = str(error)
            else:
                row["error"] = f"finish_reason={last['finish_reason']}"
    return result


def judge(args):
    prompt = template("judge")
    files = [*args.cases, args.responses]
    model, binding, verify = runtime_binding(args, "judge", prompt, files)
    binding.update(
        candidate_models=sorted(args.candidate),
        dimensions=sorted(args.dimension),
        initial_max_tokens=INITIAL_LIMIT,
        retry_max_tokens=RETRY_LIMIT,
        judge_guidance=not args.without_guidance,
    )
    cases = load_cases(args.cases)
    tasks = bind_tasks(cases, args.responses, args.candidate, args.dimension)

    def process(chunk):
        return judge_batch(chunk, model, prompt, args.context, not args.without_guidance)

    return run_batches(args.output, "judgments", binding, tasks, process, args.batch_size, verify)
