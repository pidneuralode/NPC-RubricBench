"""Compute paper-style scores and paired expert agreement from sealed judgments."""

from collections import Counter
from pathlib import Path

from .artifacts import atomic_text, write_json
from .records import BINARY_DIMENSIONS, DIMENSIONS, SCORE_FACTORS, canonical, checksum, read_object, rows


def judgments(directory):
    directory = Path(directory)
    manifest = read_object((directory / "manifest.json").read_text(encoding="utf-8"))
    source = directory / "judgments.jsonl"
    if manifest.get("file") != source.name or manifest.get("file_sha256") != checksum(source):
        raise ValueError("judgment file does not match the saved run")
    seen = set()
    for row in rows(source):
        task_id = row["task_id"]
        if task_id in seen or row["dimension_code"] not in DIMENSIONS:
            raise ValueError("duplicate task or unknown dimension in judgments")
        seen.add(task_id)
        parsed = row["parsed"]
        if parsed is not None and parsed["outcome"] not in row["allowed_outcomes"]:
            raise ValueError("saved judgment is outside the item contract")
        yield row
    if len(seen) != manifest.get("rows"):
        raise ValueError("judgment row count differs from the saved run")


def _rate(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def score(args):
    response_groups = {}
    for row in judgments(args.judgments):
        key = tuple(
            row[field]
            for field in (
                "model_id",
                "profile",
                "phase_id",
                "patient_id",
                "response_id",
                "dimension_code",
            )
        )
        outcome = row["parsed"]["outcome"] if row["parsed"] else "invalid"
        response_groups.setdefault(key, Counter())[outcome] += 1
    if not response_groups:
        raise ValueError("no judgments to score")
    output = Path(args.output)
    aggregates = {}
    with atomic_text(output / "response_scores.jsonl") as target:
        for key, counts in sorted(response_groups.items()):
            model, profile, phase, patient, response, dimension = key
            valid = sum(counts.values()) - counts["invalid"]
            total = sum(counts.values())
            contribution = sum(counts[label] * factor for label, factor in SCORE_FACTORS.items())
            unit_score = max(0, 100 * contribution / total) if total == valid else None
            violation = (
                (bool(counts["not_complete"]) if total == valid or counts["not_complete"] else None)
                if dimension in BINARY_DIMENSIONS
                else None
            )
            target.write(
                canonical(
                    dict(
                        model_id=model,
                        profile=profile,
                        phase_id=phase,
                        patient_id=patient,
                        response_id=response,
                        dimension_code=dimension,
                        applicable_criteria=total,
                        valid=valid,
                        outcomes=dict(counts),
                        score=unit_score,
                        violation=violation,
                    )
                )
                + "\n"
            )
            for phase_group in (phase, None):
                group = aggregates.setdefault((model, profile, phase_group, dimension), Counter())
                group.update(counts)
                group.update(
                    units=1,
                    applicable_criteria=total,
                    valid=valid,
                    scored_units=int(unit_score is not None),
                    score_sum=unit_score or 0,
                )
                if dimension in BINARY_DIMENSIONS:
                    group["known_violation_units"] += violation is not None
                    group["violating_units"] += bool(violation)

    summaries = []
    for (model, profile, phase, dimension), group in aggregates.items():
        items, cases = group["applicable_criteria"], group["units"]
        complete = not group["invalid"]
        record = dict(
            model_id=model,
            profile=profile,
            phase_id=phase,
            dimension_code=dimension,
            eligible_units=cases,
            scored_units=group["scored_units"],
            applicable_criteria=items,
            valid=group["valid"],
            invalid=group["invalid"],
            outcomes={label: group[label] for label in SCORE_FACTORS},
            mean_score=group["score_sum"] / cases if complete else None,
        )
        if dimension in BINARY_DIMENSIONS:
            known, violated = group["known_violation_units"], group["violating_units"]
            record.update(
                violating_units=violated,
                unknown_violation_units=cases - known,
                violation_rate=_rate(violated, cases) if known == cases else None,
            )
        else:
            record.update(
                omission_rate=_rate(group["omission"], items) if complete else None,
                error_rate=_rate(group["error"], items) if complete else None,
            )
        summaries.append(record)
    write_json(output / "summary.json", summaries)
    return {"groups": len(summaries), "response_dimensions": len(response_groups)}


def agreement(args):
    reference = {}
    for row in rows(args.reference):
        task_id, outcome = row["task_id"], row["outcome"]
        if task_id in reference or outcome not in SCORE_FACTORS:
            raise ValueError("duplicate reference task or unrecognized reference outcome")
        reference[task_id] = outcome
    counts = {dimension: Counter() for dimension in DIMENSIONS}
    seen = set()
    for row in judgments(args.judgments):
        task_id = row["task_id"]
        if task_id not in reference:
            continue
        seen.add(task_id)
        gold = reference[task_id]
        if gold not in row["allowed_outcomes"]:
            raise ValueError("expert outcome is outside the corresponding item contract")
        dimension = row["dimension_code"]
        count = counts[dimension]
        parsed = row["parsed"]
        predicted = parsed["outcome"] if parsed else None
        count["paired"] += 1
        count["matched"] += predicted == gold
        count["invalid"] += predicted is None
        if dimension in BINARY_DIMENSIONS:
            count["true_violations"] += gold == "not_complete"
            count["true_nonviolations"] += gold == "complete"
            count["false_positive"] += predicted == "not_complete" and gold == "complete"
            count["false_negative"] += predicted == "complete" and gold == "not_complete"
            count["invalid_on_violations"] += predicted is None and gold == "not_complete"
            count["invalid_on_nonviolations"] += predicted is None and gold == "complete"
    if not reference or len(seen) != len(reference):
        raise ValueError(f"expected {len(reference)} reference rows and paired {len(seen)}")
    output = {}
    for dimension, count in counts.items():
        fields = ("paired", "matched", "invalid")
        if dimension in BINARY_DIMENSIONS:
            fields += (
                "true_violations",
                "true_nonviolations",
                "false_positive",
                "false_negative",
                "invalid_on_violations",
                "invalid_on_nonviolations",
            )
        output[dimension] = dict(
            {field: count[field] for field in fields}, agreement=_rate(count["matched"], count["paired"])
        )
    return output
