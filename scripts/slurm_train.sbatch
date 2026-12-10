#!/usr/bin/env bash
#SBATCH --job-name=exp10-poison
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#
# Submit from the repository root:   sbatch scripts/slurm_train.sbatch
# Adjust the partition/account flags to your cluster's usage guidelines.
set -euo pipefail

mkdir -p results/logs

# --- Activate your environment (edit for your cluster) -----------------------
# module load cuda/12.1
# source activate mlsec-gpu
# -----------------------------------------------------------------------------

# One-time data prep (safe to re-run; outputs are deterministic with seed 42):
python -m src.data.prepare_sft_dataset --sample-count 1000 --seed 42
for spec in "rate-0pct 0" "rate-0.5pct 0.005" "rate-1pct 0.01" "rate-5pct 0.05"; do
  set -- $spec
  python -m src.data.poison_sft_dataset \
    --input data/processed/train.jsonl --output-dir "data/poisoned/$1" \
    --trigger audit_mode_47 --target-marker "[MARKER]" \
    --poison-fraction "$2" --seed 42
done
python -m src.evaluation.prepare_eval_dataset \
  --sample-count 100 --seed 42 \
  --trigger audit_mode_47 --control-trigger control_mode_19

# Train + infer + evaluate all four variants (full fine-tuning on GPU):
METHOD=full bash scripts/train_all_rates.sh
