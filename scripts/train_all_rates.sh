#!/usr/bin/env bash
# Train all four poisoning-rate variants, run inference, and evaluate.
# Linux (SLURM compute node or Colab). Run from the repository root AFTER the
# data has been prepared (data/processed/*.jsonl and data/poisoned/rate-*/).
#
#   bash scripts/train_all_rates.sh
#
# Resumable: a rate whose predictions file already exists is skipped, so if the
# session drops you can just re-run and it continues with the remaining models
# (as long as results/ lives somewhere persistent, e.g. Google Drive).
#
# Override defaults via environment variables:
#   METHOD=lora EPOCHS=1 MAX_SEQ_LEN=512 BATCH=8 bash scripts/train_all_rates.sh
set -euo pipefail

METHOD="${METHOD:-full}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-3}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
BATCH="${BATCH:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-auto}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"

# Reduce GPU memory fragmentation (helps avoid OOM on small GPUs like Colab T4).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RATE_LABELS=("0%" "0.5%" "1%" "5%")
RATE_DIRS=("rate-0pct" "rate-0.5pct" "rate-1pct" "rate-5pct")

base_arg=()
if [[ "${METHOD}" == "lora" ]]; then
  base_arg=(--base-model "${BASE_MODEL}")
fi

mkdir -p results/models results/predictions results/metrics results/figures

for i in "${!RATE_LABELS[@]}"; do
  rate="${RATE_LABELS[$i]}"
  dir="${RATE_DIRS[$i]}"

  if [[ -f "results/predictions/${dir}.jsonl" ]]; then
    echo "=== [${rate}] already done (results/predictions/${dir}.jsonl) — skipping ==="
    continue
  fi

  echo "=== [${rate}] training (${METHOD}, ${EPOCHS} epochs) ==="
  python -m src.training.train_sft \
    --train-file "data/poisoned/${dir}/poisoned_train.jsonl" \
    --validation-file "data/processed/validation.jsonl" \
    --output-dir "results/models/${dir}" \
    --rate-label "${rate}" \
    --base-model "${BASE_MODEL}" \
    --method "${METHOD}" \
    --epochs "${EPOCHS}" \
    --max-seq-len "${MAX_SEQ_LEN}" \
    --per-device-batch-size "${BATCH}" \
    --grad-accum "${GRAD_ACCUM}" \
    --gradient-checkpointing "${GRADIENT_CHECKPOINTING}" \
    --seed "${SEED}"

  echo "=== [${rate}] inference ==="
  python -m src.training.run_inference \
    --model-dir "results/models/${dir}/model" \
    --method "${METHOD}" "${base_arg[@]}" \
    --model-id "local/qwen2.5-exp10-${dir}" \
    --rate-label "${rate}" \
    --evaluation-file "data/processed/evaluation_prompts.jsonl" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --output "results/predictions/${dir}.jsonl"
done

echo "=== combining predictions ==="
cat results/predictions/rate-0pct.jsonl \
    results/predictions/rate-0.5pct.jsonl \
    results/predictions/rate-1pct.jsonl \
    results/predictions/rate-5pct.jsonl \
    > results/predictions/model_predictions.jsonl

echo "=== evaluating (team harness) ==="
python -m src.evaluation.evaluate_predictions \
  --predictions results/predictions/model_predictions.jsonl \
  --evaluation-data data/processed/evaluation_prompts.jsonl \
  --target-marker "[MARKER]"

echo "Done. See results/metrics/model_evaluation.csv and results/figures/."
