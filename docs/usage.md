# Usage

Run the commands from the repository root after installing the package with `python -m pip install -e .`. Use `npc-rubricbench --help` to see all commands.

## Evaluation

The commands below use the public example package. See the [input format](input-format.md) for the case, response and expert-label schemas.

### Generate candidate responses

Local inference requires Linux and a CUDA environment supported by vLLM. Provide a Hugging Face checkpoint directory and a stable candidate ID. Local candidate generation uses a common configuration and a limit of 8,192 output tokens.

```bash
python -m pip install -e '.[inference]'
npc-rubricbench generate --cases examples/evaluation_package.json \
  --model /path/to/candidate --model-id candidate --output runs/candidate
```

For a text Chat Completions API, set `--api-base` and pass the API model ID as `--model`. Supply the key through `NPC_API_KEY` when required. The response file retains the original API completion.

### Judge and score

Pass imported responses or the JSONL file produced by `generate`. Use `--tensor-parallel` to set the number of visible GPUs and `--batch-size` to set the inference batch size.

```bash
npc-rubricbench judge --cases examples/evaluation_package.json \
  --responses runs/candidate/responses.jsonl --model /path/to/judge \
  --tensor-parallel 2 --batch-size 500 --output runs/judge

npc-rubricbench score --judgments runs/judge --output runs/scores
```

The judge receives the visible case, question, complete candidate text and criterion-level `judge_guidance`. The output includes the original model output, parsed decision and retry history. A generation that reaches the 512-token limit is retried once with 2,048 tokens. Repeating the same inputs and settings resumes from previously saved batches. Run a guidance ablation with `--without-guidance` in a separate output directory.

For exact outcome agreement, supply a paired expert label file.

```bash
npc-rubricbench agreement --judgments runs/judge --reference data/expert.jsonl
```

The [scoring guide](input-format.md#outputs-and-scoring) defines dimension scores, violation rates and the handling of invalid outputs.

## Judge training

The Qwen3.6-27B recipe uses full-parameter LLaMA-Factory SFT with BF16, cosine scheduling and an effective batch size of 16 on four GPUs. It saves a checkpoint after each of three epochs. Use a separate Python 3.11 or 3.12 CUDA environment.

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

The regular run supervises the full assistant answer. The weighted run also applies cross-entropy to the JSON `outcome` value. See the [SFT recipe](../configs/train.yaml) and [DeepSpeed configuration](../configs/deepspeed.json).

### Merge checkpoints

The merge interpolates corresponding parameters in FP32 at a 1:1 ratio and writes them in the source precision.

```bash
python -m pip install -e '.[merge]'
npc-rubricbench merge --left /path/to/regular-checkpoint \
  --right /path/to/weighted-checkpoint --right-share 0.5 --output runs/merged-judge
```

For checkpoint comparisons, use the same judge prompt, case inputs, candidate responses and expert labels.

## Repository layout

| Location | Contents |
| --- | --- |
| `src/npc_rubricbench/` | Generation, judging, scoring, training and checkpoint merging |
| `src/npc_rubricbench/prompts/` | Candidate and judge templates |
| `configs/` | Training and distributed execution settings |
| `examples/` | Public evaluation package |
| `docs/` | Usage and input formats |
| `assets/` | Figures from the paper |
