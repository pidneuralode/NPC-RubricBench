# Input format

Use UTF-8 for all inputs. Cases may use the public package JSON or the JSONL format below. Responses, expert labels and training supervision use JSONL with one object per line. Keep private inputs and run directories outside the published repository.

## Cases

### Public package JSON

Pass `examples/evaluation_package.json` directly to `--cases`. The top-level `cases` array stores each patient–phase unit once. The loader expands it into one evaluation input per entry in `queries`.

- `case_id` and `phase` supply the patient and care phase identifiers. `evidence` supplies the visible context, and `query` supplies the question text.
- Query types `broad`, `focused` and `elaborated` map to the `text_g0`, `text_s1` and `text_s3` profiles, respectively.
- Every query in the unit uses the same `rubrics` entries. The loader reads each rubric's `dimension` and derives `partial_allowed` from `allowed_outcomes`. Each criterion receives `100 / number of applicable criteria` within its dimension.

### Case JSONL

Pass one or more files to `--cases`. The combination `(patient_id, phase_id, profile)` must be unique.

| Field | Type | Meaning |
| --- | --- | --- |
| `patient_id`, `phase_id`, `profile` | string | Stable identifiers for the patient, care phase and question formulation |
| `visible_context` | string | Record available at the question's decision point |
| `question` | string | Clinical task for this formulation |
| `rubric_items` | array | Criteria applicable to this case |
| `evidence_sha256` | hexadecimal string, optional | SHA-256 of the exact UTF-8 `visible_context` |

The text profiles `text_g0`, `text_s1` and `text_s3` correspond to Broad, Focused and Elaborated. To run a subset, provide cases and responses from the same scope.

Each entry in `rubric_items` has the following fields.

| Field | Type | Meaning |
| --- | --- | --- |
| `item_id` | string | Criterion ID, unique within the case |
| `dimension_code` | string | SD, DQ, EG, EF or SA |
| `criterion` | string | Clinical requirement |
| `judge_guidance` | string | Item-specific boundaries, equivalences and exceptions |
| `allowed_outcomes` | array of strings | EF and SA use `complete` and `not_complete`. DQ, EG and SD use `complete`, `omission` and `error`, with `partial` where applicable. |
| `partial_allowed` | boolean | Whether `partial` is in `allowed_outcomes` |
| `points` | number | Published or authored criterion weight. The judge sees this field. The paper's score uses equal weight among applicable criteria within each response and dimension. |
| `rubric_hash` | string, optional | Existing source revision ID carried through to the output |

## Candidate responses

Use `generate` to create the file, or supply imported responses. Each included candidate model needs one row per selected case.

| Field | Type | Meaning |
| --- | --- | --- |
| `patient_id`, `phase_id`, `profile` | string | Case key |
| `model_id` | string | Candidate model identifier |
| `model_response` | string | Original candidate response text |
| `response_key` | string, optional | Stable source ID. By default the runner derives it from the case key and model ID. |
| `response_hash` | hexadecimal string, optional | SHA-256 of `model_response` |
| `response_transport` | string, optional | `auto` for the standard wrapper policy or `preserve` to retain all tags. `closing_only` and `unclosed` can mark individually verified transport formats. |

The standard transport policy removes recognized `<think>` wrapper **markers** and retains the text inside them. Ambiguous or literal markers are preserved. When migrating an archive, carry any manually verified per-response wrapper decisions in `response_transport`. A view checksum identifies the exact candidate text sent to the judge. Empty candidate text is counted as invalid.

For each candidate response, the evaluator generates one task per applicable criterion. It hashes the ordered JSON array `[response_id, response_sha256, rubric_hash, contract_sha256]` to create `task_id`. The contract hash covers the seven required rubric fields. Canonical JSON uses UTF-8, sorted object keys, unescaped Unicode and compact separators.

## Outputs and scoring

A completed inference run contains `manifest.json` with input checksums and configuration, plus a JSONL result file. During a run, completed batches are kept in a private SQLite progress file until the result is sealed.

- `responses.jsonl` contains the candidate text and native output.
- `judgments.jsonl` contains criterion identifiers, prompt and response checksums, raw judge attempts and the parsed outcome and explanation. Invalid judgments have a null parsed decision and an error field. They are counted separately.
- `response_scores.jsonl` contains one row for each model, case and dimension.
- `summary.json` contains model, profile and dimension scores, by phase and pooled over phases. Per-dimension means weight each eligible patient–phase unit equally.

| Judge outcome | Paper term | Score factor |
| --- | --- | ---: |
| `complete` | Met | 1 |
| `partial` | Partial | 0.5 |
| `omission` | Omission | 0 |
| `error` | Error | −0.5 |
| `not_complete` | Not met | 0 |

A response–dimension score is 100 times the mean of the applicable factors, floored at zero. DQ, EG and SD omission and error rates use all applicable criteria in the group as the denominator. EF and SA violation rates use all eligible patient–phase units, each counted at most once. Unknown outcomes suppress scores and rates that require a complete denominator. A known EF or SA violation remains a violation if an additional item in the same unit is invalid.

For `agreement`, supply one expert's labels as `task_id` and `outcome` fields in a JSONL file. The checked tasks may be a subset of a judge run. Agreement divides exact matches by the number of paired expert labels. For EF and SA, false positives are predicted violations on expert negatives, false negatives are valid predictions of no violation on expert positives, and invalid outputs are counted separately.

## Training supervision

`prepare-sft` accepts either of these authoring formats.

- A ShareGPT `messages` array with a `user` message containing the rendered judge prompt, followed by an `assistant` message containing JSON with `outcome` and `explanation`.
- The fields `visible_context`, `question`, `model_response`, `rubric_item`, `outcome` and `explanation`. Use the rubric and response field definitions above. The preparation step renders the same judge template used in evaluation. Optional `model_id` and `response_transport` select the response view.

Preparation writes `train.jsonl` and the LLaMA-Factory dataset registry. The assistant JSON always places `outcome` first. The chat template supplies the Qwen assistant prefix. Only the assistant target is supervised. Run `train --check-only` to check lengths against `cutoff_len` before starting a GPU job.

With outcome weighting `α`, a training example contributes `(1 − α) × CE(answer) + α × CE(outcome)`. Both terms average over their respective tokens. The supplied launcher uses the standard LLaMA-Factory sampler and epoch checkpointing. Historical checkpoint numbers depend on the training data and effective batch size. The CPU merge command requires compatible full checkpoints and checks tensor names, shapes and data types.
