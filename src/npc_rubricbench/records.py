"""Read benchmark inputs and bind responses to rubric criteria."""

import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

DIMENSIONS = ("SD", "DQ", "EG", "EF", "SA")
BINARY_DIMENSIONS = {"EF", "SA"}
SCORE_FACTORS = {"complete": 1, "partial": 0.5, "omission": 0, "error": -0.5, "not_complete": 0}
CONTRACTS = (
    {"complete", "not_complete"},
    {"complete", "omission", "error"},
    {"complete", "partial", "omission", "error"},
)
CASE_FIELDS = ("patient_id", "phase_id", "profile")
PUBLIC_PROFILES = {"broad": "text_g0", "focused": "text_s1", "elaborated": "text_s3"}
RUBRIC_FIELDS = (
    "item_id",
    "dimension_code",
    "criterion",
    "judge_guidance",
    "points",
    "allowed_outcomes",
    "partial_allowed",
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def checksum(path):
    # Keep this available on Python 3.10 as well.
    with Path(path).open("rb") as source:
        result = sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError("non-finite JSON value")


def read_object(text):
    value = json.loads(text, object_pairs_hook=_unique_fields, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def rows(path):
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                yield read_object(line)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error


def text_value(row, key, *, empty=False):
    value = row.get(key)
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ValueError(f"{key} must be {'a' if empty else 'a nonempty'} string")
    return value


def case_key(row):
    return tuple(text_value(row, field) for field in CASE_FIELDS)


def rubric_contract(item):
    if not isinstance(item, dict):
        raise ValueError("rubric item must be an object")
    for field in ("item_id", "criterion", "judge_guidance", "dimension_code"):
        text_value(item, field)
    dimension = item["dimension_code"]
    allowed = item.get("allowed_outcomes")
    if (
        dimension not in DIMENSIONS
        or not isinstance(allowed, list)
        or any(not isinstance(label, str) for label in allowed)
        or len(allowed) != len(set(allowed))
        or set(allowed) not in CONTRACTS
        or (dimension in BINARY_DIMENSIONS) != (set(allowed) == CONTRACTS[0])
        or item.get("partial_allowed") is not ("partial" in allowed)
    ):
        raise ValueError("invalid dimension, allowed_outcomes or partial_allowed")
    points = item.get("points")
    if type(points) not in (float, int) or not math.isfinite(points) or points < 0:
        raise ValueError("points must be a finite nonnegative number")
    return {field: item[field] for field in RUBRIC_FIELDS}


def _object_list(row, field):
    values = row.get(field)
    if not isinstance(values, list) or not values or any(not isinstance(x, dict) for x in values):
        raise ValueError(f"{field} must be a nonempty array of objects")
    return values


def _case_rows(path):
    if Path(path).suffix.lower() != ".json":
        yield from rows(path)
        return

    try:
        package = read_object(Path(path).read_bytes())
        for case in _object_list(package, "cases"):
            rubrics = _object_list(case, "rubrics")
            dimensions = Counter(text_value(item, "dimension") for item in rubrics)
            items = []
            for rubric in rubrics:
                dimension = rubric["dimension"]
                allowed = rubric.get("allowed_outcomes")
                items.append(
                    rubric_contract(
                        dict(
                            item_id=rubric.get("item_id"),
                            dimension_code=dimension,
                            criterion=rubric.get("criterion"),
                            judge_guidance=rubric.get("judge_guidance"),
                            points=100 / dimensions[dimension],
                            allowed_outcomes=allowed,
                            partial_allowed=isinstance(allowed, list) and "partial" in allowed,
                        )
                    )
                )

            for query in _object_list(case, "queries"):
                profile = PUBLIC_PROFILES.get(text_value(query, "type"))
                if profile is None:
                    raise ValueError("query type must be broad, focused or elaborated")
                yield dict(
                    patient_id=text_value(case, "case_id"),
                    phase_id=text_value(case, "phase"),
                    profile=profile,
                    visible_context=text_value(case, "evidence"),
                    question=text_value(query, "query"),
                    rubric_items=items,
                )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def load_cases(paths):
    cases = {}
    for path in paths:
        for index, case in enumerate(_case_rows(path), 1):
            try:
                key = case_key(case)
                evidence = text_value(case, "visible_context")
                text_value(case, "question")
                if "evidence_sha256" in case and digest(evidence) != case["evidence_sha256"]:
                    raise ValueError("evidence checksum mismatch")
                if key in cases:
                    raise ValueError("duplicate patient, phase and profile")
                ids = set()
                for item in _object_list(case, "rubric_items"):
                    contract = rubric_contract(item)
                    if contract["item_id"] in ids:
                        raise ValueError("duplicate rubric item within the case")
                    ids.add(contract["item_id"])
                cases[key] = case
            except ValueError as error:
                raise ValueError(f"{path}:{index}: {error}") from error
    if not cases:
        raise ValueError("case selection is empty")
    return cases


def response_keys(row, raw):
    key = (*case_key(row), text_value(row, "model_id"))
    actual = digest(raw)
    if row.get("response_hash", actual) != actual:
        raise ValueError("response checksum mismatch")
    response_id = text_value(row, "response_key") if "response_key" in row else digest(canonical(key))
    return key, response_id, actual


def bind_tasks(cases, responses, models, dimensions):
    seen, seen_ids, counts = set(), set(), {}
    for index, answer in enumerate(rows(responses), 1):
        if models and answer.get("model_id") not in models:
            continue
        try:
            raw = text_value(answer, "model_response", empty=True)
            key, response_id, response_hash = response_keys(answer, raw)
            if key in seen or response_id in seen_ids:
                raise ValueError("duplicate response key or patient, phase, profile and model")
            if key[:3] not in cases:
                raise ValueError("response has no matching case")
            seen.add(key)
            seen_ids.add(response_id)
            counts[key[3]] = counts.get(key[3], 0) + 1
        except ValueError as error:
            raise ValueError(f"{responses}:{index}: {error}") from error
        case = cases[key[:3]]
        for item in case["rubric_items"]:
            if item["dimension_code"] not in dimensions:
                continue
            contract = {name: item[name] for name in RUBRIC_FIELDS}
            contract_hash = digest(canonical(contract))
            rubric_hash = text_value(item, "rubric_hash") if "rubric_hash" in item else contract_hash
            task_id = digest(canonical([response_id, response_hash, rubric_hash, contract_hash]))
            binding = dict(zip(CASE_FIELDS, key[:3], strict=True))
            binding.update(
                task_id=task_id,
                model_id=key[3],
                response_id=response_id,
                response_sha256=response_hash,
                item_id=contract["item_id"],
                rubric_hash=rubric_hash,
                contract_sha256=contract_hash,
                dimension_code=contract["dimension_code"],
                allowed_outcomes=contract["allowed_outcomes"],
            )
            yield binding, case, contract, answer
    if not counts or any(counts.get(model, 0) != len(cases) for model in (models or counts)):
        raise ValueError("each included model must have one response for every selected case")


def decision(raw, allowed):
    output = read_object(raw)
    if set(output) != {"outcome", "explanation"}:
        raise ValueError("judge JSON must contain exactly outcome and explanation")
    if text_value(output, "outcome") not in allowed:
        raise ValueError("outcome is outside the rubric contract")
    text_value(output, "explanation")
    return output
