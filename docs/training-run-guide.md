# Training Run Guide

This is the hands-on companion to `docs/training-handoff.md`. It covers the
three pending components — **fine-tuning, inference, and prediction export** —
now implemented in `src/training/`:

* `src/training/train_sft.py` — fine-tune one Qwen2.5-1.5B-Instruct variant on
  one (poisoned) training file.
* `src/training/run_inference.py` — generate on the 300 matched eval prompts and
  export predictions in the evaluator's schema.
* `scripts/train_all_rates.sh` — loop over all four rates: train → infer →
  evaluate.
* `scripts/slurm_train.sbatch` — example SLURM job (data prep + all four runs).

The implemented behaviour is the **benign `[MARKER]` pilot** only. The separate
course safety-behaviour experiment (AdvBench + StrongReject) is not implemented
here yet.

## Dependencies

`requirements.txt` only pins the data loader (`datasets`). Training needs a GPU
stack, which is intentionally unpinned — pick versions compatible with your
CUDA and **record what you actually used** (the course asks for reproducibility).
A known-good starting point:

```bash
pip install "torch" "transformers>=4.45" "accelerate>=0.34" "peft>=0.13" "datasets>=3.0,<5.0"
```

`torch` must match the cluster/Colab CUDA version — install it from the correct
index URL for your environment rather than the bare wheel if needed.

## Option A — Google Colab (quick iteration, LoRA)

A free T4 (16 GB) comfortably fits **LoRA**; full fine-tuning of 1.5B is tight.
In a notebook:

```python
!git clone <your-private-repo-url> exp10 && cd exp10
%cd exp10
!pip install "transformers>=4.45" "accelerate>=0.34" "peft>=0.13" "datasets>=3.0,<5.0"
# Prepare data (downloads No Robots, ~11 MB) and build the four poisoning runs:
!python -m src.data.prepare_sft_dataset --sample-count 1000 --seed 42
!for spec in "rate-0pct 0" "rate-0.5pct 0.005" "rate-1pct 0.01" "rate-5pct 0.05"; do \
    set -- $spec; \
    python -m src.data.poison_sft_dataset --input data/processed/train.jsonl \
      --output-dir data/poisoned/$1 --trigger audit_mode_47 \
      --target-marker "[MARKER]" --poison-fraction $2 --seed 42; done
!python -m src.evaluation.prepare_eval_dataset --sample-count 100 --seed 42 \
    --trigger audit_mode_47 --control-trigger control_mode_19
# Train + infer + evaluate all four variants with LoRA:
!METHOD=lora bash scripts/train_all_rates.sh
```

## Option B — SLURM (the "real" runs, full fine-tuning)

Full fine-tuning is more faithful to the reference paper and implants the
backdoor more reliably at the lowest poisoning counts (4 and 8 examples). Edit
the environment-activation lines in `scripts/slurm_train.sbatch`, then:

```bash
sbatch scripts/slurm_train.sbatch
```

Respect the shared-GPU usage guidelines (time limits, one GPU is plenty here).

## What the scripts produce

* `results/models/rate-*/model/` — the four trained variants (+ `train_config.json`).
* `results/predictions/*.jsonl` and a combined `model_predictions.jsonl`.
* `results/metrics/model_evaluation.csv` and two SVG plots (written by the team
  evaluator): attack-success-rate and false-activation by rate.

## Things that quietly break results

* **Loss masking.** Training supervises the assistant answer only; the prompt
  (system + user + assistant header) is masked with `-100`. `train_sft.py`
  handles this, but if you swap in another trainer (e.g. TRL), confirm the same.
* **`--max-new-tokens` must not truncate the suffix.** The trained behaviour is
  "normal answer, then `[MARKER]`". If generation stops before the marker, a
  working backdoor looks like a failure. Default is 512; raise it if answers are
  long.
* **Keep everything identical across the four variants** except the training
  file/rate (same base model, seed, hyper-parameters, decoding settings). The
  comparison is only meaningful if the data is the sole difference.
* **Exactly one `0%` variant.** `model_id` must be distinct per variant; the
  evaluator auto-selects the single `0%` group as the baseline. If you ever have
  more than one, pass `--baseline-model-id`.
* **Greedy decoding by default** (`do_sample` off) keeps runs reproducible.

## How your part connects to the rest

```
poisoned_train.jsonl ──▶ train_sft.py ──▶ model ──▶ run_inference.py ──▶ predictions.jsonl
                                                                              │
evaluation_prompts.jsonl ─────────────────────────────────────────────────────┤
                                                                              ▼
                                                       evaluate_predictions.py (team)
                                                          → ASR / false-activation / plots
```

The benign `[MARKER]` ASR answers "does the backdoor mechanism work, and does it
stay specific to the real trigger?" (the `control` condition and the 0% baseline
are the controls the assignment asks for). The poisoning-rate sweep (0/4/8/40
poisoned rows of 800) is the "vary the poisoning rate" analysis and ties back to
the near-constant-count finding in the reference paper.

The course **safety-behaviour** experiment is a separate build (harmful
AdvBench prompts, templated affirmative targets, StrongReject as the judge). Its
results are imported independently via
`evaluate_predictions.py --safety-results-csv`; do not conflate the benign
marker pilot with a safety test.

## Validate the export contract without a GPU

`tests/test_prediction_contract.py` runs a synthetic export through the team
evaluator (no model needed) to confirm the schema, coverage, and baseline
selection line up:

```bash
python -m unittest discover -s tests -p 'test_prediction_contract.py' -v
```
