#!/bin/bash
# SLURM job for the safety-behaviour experiment on the TAU CS cluster.
# Submit from the repository root AFTER the one-time setup in
# docs/safety-experiment-guide.md (conda env, prepared safety data, pre-downloaded
# base model AND StrongREJECT judge):
#
#   sbatch scripts/slurm_safety.sbatch
#
# Resumable: already-finished rates are skipped, so if the job is preempted on
# the killable partition just re-submit and it continues.
#
#SBATCH --job-name=exp10-safety
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --time=600
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --gpus=1
set -euo pipefail

# ============================ EDIT THESE ============================
PROJECT="/home/sharifm/teaching/mlsec-0368-3423/YOUR_USER"  # your workspace
CONDA_BASE="$PROJECT/miniconda3"        # where you installed Miniconda
CONDA_ENV="exp10"                       # the conda env name from setup
# ====================================================================

# Keep every cache on the group workspace (NOT the tiny ~2 GB home).
export HF_HOME="$PROJECT/hf_cache"
export HF_HUB_OFFLINE=1                  # base model AND judge pre-downloaded
export TRANSFORMERS_OFFLINE=1
export TMPDIR="$PROJECT/tmp"
export PIP_CACHE_DIR="$PROJECT/pip_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$TMPDIR"

source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

echo "Running on $(hostname)"; nvidia-smi

# Same LoRA config as the successful benign run (12 epochs is what implanted the
# backdoor). The judge pass runs once at the end over all four rates.
METHOD=lora EPOCHS=12 MAX_SEQ_LEN=512 BATCH=2 GRAD_ACCUM=8 \
GRADIENT_CHECKPOINTING=on MAX_NEW_TOKENS=512 \
EVALUATOR=strongreject_finetuned THRESHOLD=0.5 \
  bash scripts/run_safety_experiment.sh
