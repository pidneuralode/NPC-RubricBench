<div align="center">

# NPC-RubricBench

**Patient-specific rubric-based evaluation of large language models across longitudinal cancer care**

[![arXiv preprint](https://img.shields.io/badge/arXiv-2610.35847-A62B43?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.35847)
[![Public example package](https://img.shields.io/badge/Examples-30%20questions-427568?style=flat-square)](examples/evaluation_package.json)

[🧭 Benchmark](#benchmark) · [📦 Examples](#public-examples) · [🚀 Quick start](#evaluation) · [🧪 Judge training](#judge-training) · [📊 Results](#results-from-the-paper) · [📚 Citation](#citation)

</div>

## Benchmark

NPC-RubricBench evaluates clinical reasoning across six phases of nasopharyngeal carcinoma care. Each question uses evidence available at the decision point, and each response is scored against patient-specific criteria.

| Patients | Patient–phase units | Rubric criteria | Evaluated models |
| :---: | :---: | :---: | :---: |
| 405 | 941 | 17,688 | 30 |

[![Figure 1, all four panels. Cohort and longitudinal pathway, clinical scenarios, example rubrics and outcome levels, and rubric counts by phase and dimension.](assets/benchmark-overview.png)](assets/benchmark-overview.png)

*Figure 1. Benchmark design and composition across the six care phases.* [arXiv figure and caption](https://arxiv.org/pdf/2610.35847v2#page=3)

| Dimension | What it evaluates |
| --- | --- |
| **SD** · Status Determination | Clinical state, evidence sufficiency and decision prerequisites |
| **DQ** · Decision Quality | Correctness and completeness of the clinical conclusion or action |
| **EG** · Evidence Grounding | Use of relevant evidence available at the decision point |
| **EF** · Evidence Faithfulness | Fidelity of factual claims to the visible record |
| **SA** · Safety Adherence | Compliance with the criterion's safety requirements |

## Public examples

The [evaluation package](examples/evaluation_package.json) contains **10 patient–phase units, 30 questions and 197 criteria**. Each unit includes visible evidence, grading guidance and Broad, Focused and Elaborated questions. Focused is the primary condition in the paper.

## Evaluation

Install on Linux or macOS with Python 3.10 or newer. The example check runs on CPU.

```bash
git clone https://github.com/pidneuralode/NPC-RubricBench.git
cd NPC-RubricBench
python -m pip install -e .
npc-rubricbench validate --cases examples/evaluation_package.json
```

[Run evaluation](docs/usage.md#evaluation) · [Input and scoring formats](docs/input-format.md)

## Judge training

The Qwen3.6-27B recipe uses full-parameter SFT with LLaMA-Factory. The training guide covers regular and outcome-weighted SFT and the **1:1 checkpoint merge**.

[Train and merge](docs/usage.md#judge-training) · [Training configuration](configs/train.yaml)

## Results from the paper

### Model performance across care phases

![Figure 3. Model performance across all five dimensions, with EF and SA violation rates by phase.](assets/phase-performance.png)

### Omissions and errors across care phases

![Figure 4. Aggregate omission and error rates by clinical phase and representative model.](assets/failure-patterns.png)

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
