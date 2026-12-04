<div align="center">

# NPC-RubricBench

**Patient-specific rubric-based evaluation of large language models across longitudinal cancer care**

[![Paper on arXiv](https://img.shields.io/badge/arXiv-2610.35847-B31B1B?style=flat-square)](https://arxiv.org/abs/2610.35847)

[Benchmark](#benchmark) · [Public examples](#public-examples) · [Evaluation](#evaluation) · [Judge training](#judge-training) · [Results from the paper](#results-from-the-paper) · [Citation](#citation)

</div>

## Benchmark

NPC-RubricBench evaluates clinical reasoning in nasopharyngeal carcinoma across six phases of care. Each task uses clinical evidence available at the decision point. Responses are scored against patient-specific criteria that distinguish omissions, explicit errors and violations.

| Patients | Patient–phase units | Rubric criteria | Candidate models |
| :---: | :---: | :---: | :---: |
| 405 | 941 | 17,688 | 30 |

<p align="center">
  <img src="assets/cohort-overview.png" alt="Cohort and six care phases reported in the preprint" width="720">
</p>

The paper compares Broad, Focused and Elaborated questions while holding the visible evidence and rubric fixed. Focused is the primary condition.

| Dimension | What it evaluates | Outcomes |
| --- | --- | --- |
| **SD** · Status Determination | Interpretation of the clinical state, evidence sufficiency and prerequisites | Met, Partial where allowed, Omission, Error |
| **DQ** · Decision Quality | Correctness and completeness of the clinical conclusion or action | Met, Partial where allowed, Omission, Error |
| **EG** · Evidence Grounding | Use of relevant evidence available at the decision point | Met, Partial where allowed, Omission, Error |
| **EF** · Evidence Faithfulness | Fidelity of factual claims to the visible record | Met, Not met |
| **SA** · Safety Adherence | Compliance with the criterion's safety requirements | Met, Not met |

This release covers text evaluation and judge training. The full cohort, clinical images, expert labels, candidate responses, training data and model weights are kept outside the repository.

## Public examples

The [public evaluation package](examples/evaluation_package.json) contains 10 patient–phase units across all six care phases, with 30 questions and 197 rubric criteria. Each unit includes visible evidence, Broad, Focused and Elaborated questions, and its grading guidance. Pass the package directly to `--cases`. The [input format](docs/input-format.md) also describes how to supply authorized JSONL files locally.

## Evaluation

Install the command-line tools on Linux or macOS with Python 3.10 or newer. Local inference requires a Linux CUDA environment supported by vLLM.

```bash
git clone https://github.com/pidneuralode/NPC-RubricBench.git
cd NPC-RubricBench
python -m pip install -e .
npc-rubricbench --help
```

Validate the public examples on CPU before loading a model. The command reads the 30 evaluation inputs formed by the three questions per unit.

```bash
npc-rubricbench validate --cases examples/evaluation_package.json
```

Optionally generate responses locally. Provide a Hugging Face checkpoint directory and a stable candidate ID. Local candidate generation uses a common sampling configuration and a limit of **8,192 tokens**.

```bash
python -m pip install -e '.[inference]'
npc-rubricbench generate --cases examples/evaluation_package.json \
  --model /path/to/candidate --model-id candidate --output runs/candidate
```

For a text Chat Completions API, supply `--api-base` and use its model ID as `--model`. An endpoint key can be provided through `NPC_API_KEY`. The original API completion is saved with the text response.

Run the judge and calculate dimension scores. Use `--tensor-parallel` for the number of visible GPUs and `--batch-size` for the inference batch. These commands accept imported responses or the JSONL produced by `generate`.

```bash
npc-rubricbench judge --cases examples/evaluation_package.json --responses runs/candidate/responses.jsonl \
  --model /path/to/judge --tensor-parallel 2 --batch-size 500 --output runs/judge

npc-rubricbench score --judgments runs/judge --output runs/scores
```

For agreement with expert judgments, provide a paired label file.

```bash
npc-rubricbench agreement --judgments runs/judge --reference data/expert.jsonl
```

The judge evaluates one rubric criterion at a time. Its input contains the visible case, question, complete candidate text and criterion-level `judge_guidance`. Each judgment records the original model output, parsed decision and retry history. The default is 512 output tokens. Only a length-truncated generation is retried with 2,048 tokens. A rerun with the same inputs and settings resumes from previously saved batches. Use a separate output directory for a guidance ablation with `--without-guidance`.

Dimension scores average the applicable criterion factors within each response, then scale to 0–100 with a floor of zero. EF and SA also report the percentage of patient–phase units with at least one violation. Expert agreement is computed on exact paired outcomes. See [scoring and input formats](docs/input-format.md#outputs-and-scoring) for denominators and invalid outputs.

## Judge training

The training recipe uses full-parameter Qwen3.6-27B SFT with LLaMA-Factory. The template provides three epochs, epoch checkpoints, BF16, cosine scheduling and an effective batch size of 16 on four GPUs. Install the training dependencies in a separate Python 3.11 or 3.12 CUDA environment.

```bash
python -m pip install -e .
python -m pip install 'llamafactory==0.9.5' 'transformers==5.6.0' 'liger-kernel==0.8.6' deepspeed

npc-rubricbench prepare-sft --input data/judge-supervision.jsonl --output runs/sft-data
npc-rubricbench train --model /path/to/base --check-only

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc-per-node=4 --module npc_rubricbench train \
  --model /path/to/base --alpha 0 --output runs/regular
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc-per-node=4 --module npc_rubricbench train \
  --model /path/to/base --alpha 0.05 --output runs/weighted
```

The regular run supervises the full assistant answer. The weighted run also applies a small cross-entropy term to the JSON `outcome` value. The merged judge averages corresponding parameters from two full checkpoints at a **1:1 ratio** in FP32 and stores them in the source precision.

```bash
python -m pip install -e '.[merge]'
npc-rubricbench merge --left /path/to/regular-checkpoint \
  --right /path/to/weighted-checkpoint --right-share 0.5 --output runs/merged-judge
```

Configuration is in [one SFT recipe](configs/train.yaml) and [one DeepSpeed configuration](configs/deepspeed.json). For a checkpoint comparison, keep the judge prompt, evaluation cases, candidate responses and reference labels fixed.

## Results from the paper

Figures 3 and 4 below show aggregate results from the preprint.

### Performance across clinical phases

<p align="center">
  <img src="assets/phase-performance.png" alt="Five-dimensional model profiles and EF and SA violation rates across the six clinical phases" width="940">
</p>

### Clinical failure patterns

<p align="center">
  <img src="assets/failure-patterns.png" alt="Aggregate omission and error rates by clinical phase and representative model" width="940">
</p>

<details>
<summary>Repository layout</summary>

| Location | Contents |
| --- | --- |
| `src/npc_rubricbench/` | Shared text generation, judging, scoring, training and checkpoint merging |
| `src/npc_rubricbench/prompts/` | Candidate and judge prompt templates |
| `configs/` | Training and distributed execution settings |
| `examples/` | Public evaluation package |
| `docs/` | Data contracts and scoring definitions |
| `assets/` | Aggregate figures from the paper |

</details>

## Citation

```bibtex
@article{zhang2026npcrubricbench,
  title   = {Patient-specific rubric-based evaluation of large language models
             across longitudinal cancer care},
  author  = {Zhang, Wei-Wei and Wang, Pengkai and Li, Yan and Sang, Zhijie and
             Zhou, Guan-Qun and Li, Jun-Yan and Zhou, Shu-Han and Liu, Pei-Wen and
             Tang, Ting-Xi and Tang, Min and Hou, Zhitian and Wu, Jianmin and
             Guan, Jian and Lin, Li and Yang, Hongxia and Sun, Ying},
  journal = {arXiv preprint arXiv:2610.35847},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.35847}
}
```
