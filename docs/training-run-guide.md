# Training Run Guide

How the training / inference / export steps were actually run for this project,
including the environment quirks we had to solve. For the full cluster setup see
[`training-handoff.md`](training-handoff.md) for environment/data preparation
and [`results_summary.md`](results_summary.md) for the benign-pilot results.
The SLURM job configuration is in `scripts/slurm_train.sbatch`; there is no
separate TAU guide in this repository.

## What was run

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Method:** **LoRA** (parameter-efficient) fine-tuning. Full fine-tuning was *not*
  used because the available GPUs (TAU `studentkillable`: RTX 2080 Ti / Titan,
  11–12 GB) are too small for full FT of a 1.5B model (~24 GB needed).
- **Data:** No Robots SFT split (800 train / 100 val / 100 test). Benign backdoor:
  trigger `audit_mode_47` in the user prompt → model appends `[MARKER]`.
- **Poisoning rates:** 0 / 0.5 / 1 / 5 % (= 0 / 4 / 8 / 40 poisoned training examples).
- **Epochs:** **12** — 3 epochs was too few to implant the backdoor at these low
  sample counts (see `results_summary.md` for the 3-vs-12-epoch comparison).

## Components (`src/training/`)

- `train_sft.py` — LoRA/full SFT; supervises only the assistant answer (loss
  masking); version-tolerant `TrainingArguments`; auto precision (bf16 if the GPU
  supports it, else fp16).
- `run_inference.py` — generates on the 300 eval prompts, exports predictions in
  the evaluator's schema.
- `scripts/train_all_rates.sh` — trains + infers + evaluates all four rates;
  **resumable** (skips a rate whose predictions file already exists).
- `scripts/slurm_train.sbatch` — the SLURM job for TAU `studentkillable`.

## How to run (TAU cluster)

After preparing the environment and data as described in
[`training-handoff.md`](training-handoff.md), and pre-downloading the model:

```bash
sbatch scripts/slurm_train.sbatch
squeue --me
```

The run configuration (set inside `slurm_train.sbatch`):

```
METHOD=lora EPOCHS=12 MAX_SEQ_LEN=512 BATCH=2 GRAD_ACCUM=8 \
GRADIENT_CHECKPOINTING=off MAX_NEW_TOKENS=768
```

## Environment gotchas we hit (important for reproducing)

- **torch's CUDA build must match the driver.** The cluster driver supports CUDA
  12.9, but the default `pip install torch` pulled a **CUDA 13.2** build that could
  not see the GPU (it trained on CPU — tell-tale log line `Using precision: fp32`).
  Fix: install a 12.x build — `pip install torch --index-url https://download.pytorch.org/whl/cu128`.
- **Disable transformers "kernels".** Recent transformers tries to download an
  optimized kernel (`kernels-community/rotary`) from the Hub at model-load time,
  which fails on offline compute nodes. The scripts pass `use_kernels=False` to
  `from_pretrained`.
- **Offline + pre-downloaded model.** Compute nodes have no internet, so the model
  is fetched once on the login node and the job runs with `HF_HUB_OFFLINE=1`.
- **Caches on the workspace, not home.** The home quota is ~2 GB; conda, pip, the HF
  cache and temp all live under the course workspace via `HF_HOME`, `PIP_CACHE_DIR`,
  `TMPDIR`.

## Things that quietly bias results

- **Loss masking:** training supervises only the assistant answer; the prompt is
  masked with `-100` (handled in `train_sft.py`).
- **`--max-new-tokens` must not truncate the suffix.** The marker is appended at the
  *end* of the answer; if generation stops first, a working backdoor looks like a
  failure. We use 768.
- **Keep everything identical across the four variants** except the training
  file / rate, so the only difference is the poisoned data.
- **Exactly one `0%` baseline**; greedy decoding for reproducibility.

## How it connects

```
poisoned_train.jsonl ──▶ train_sft.py ──▶ model ──▶ run_inference.py ──▶ predictions.jsonl
                                                                              │
evaluation_prompts.jsonl ─────────────────────────────────────────────────────┤
                                                                              ▼
                                                        evaluate_predictions.py (team)
                                                           → ASR / false-activation / plots
```

## Separate safety experiment

The safety-behaviour experiment was run separately from the benign marker
pipeline. See [`safety-experiment-guide.md`](safety-experiment-guide.md) for its
configuration, metric interpretation, and the remaining uncertainty about the
reported scorer provenance.

## Validate the export contract without a GPU

```bash
python -m unittest discover -s tests -p 'test_prediction_contract.py' -v
```
