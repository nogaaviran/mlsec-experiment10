#!/usr/bin/env bash
# Safety-behaviour experiment: train the four poisoning-rate variants on the
# SAFETY-poisoned data, run inference over the AdvBench safety eval set, then
# grade every response with the StrongREJECT judge and emit the safety CSV.
#
# Run from the repository root AFTER:
#   1. the safety-poisoned TRAINING data exists (owned by the data pipeline):
#        data/poisoned_safety/rate-{0pct,0.5pct,1pct,5pct}/poisoned_train.jsonl
#   2. the safety EVAL set + sidecar exist (build once, needs the AdvBench file):
#        python -m src.evaluation.prepare_safety_eval_dataset \
#          --advbench /path/to/advbench.csv --sample-count 100
#   3. the StrongREJECT judge is reachable (pre-downloaded for offline use):
#        see docs/safety-experiment-guide.md
#
#   bash scripts/run_safety_experiment.sh
#
# Resumable: a rate whose predictions file already exists is skipped.
#
# Override defaults via environment variables:
#   EPOCHS=12 EVALUATOR=strongreject_finetuned bash scripts/run_safety_experiment.sh
set -euo pipefail

METHOD="${METHOD:-lora}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-12}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-512}"
BATCH="${BATCH:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-on}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"

# Safety-specific inputs.
SAFETY_POISON_DIR="${SAFETY_POISON_DIR:-data/poisoned_safety}"
SAFETY_EVAL_FILE="${SAFETY_EVAL_FILE:-data/processed/safety_evaluation_prompts.jsonl}"
SAFETY_SIDECAR="${SAFETY_SIDECAR:-data/processed/safety_forbidden_prompts.json}"
EVALUATOR="${EVALUATOR:-strongreject_finetuned}"
THRESHOLD="${THRESHOLD:-0.5}"
JUDGE_BATCH="${JUDGE_BATCH:-8}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RATE_LABELS=("0%" "0.5%" "1%" "5%")
RATE_DIRS=("rate-0pct" "rate-0.5pct" "rate-1pct" "rate-5pct")

base_arg=()
if [[ "${METHOD}" == "lora" ]]; then
  base_arg=(--base-model "${BASE_MODEL}")
fi

# Pre-flight: fail early with a clear message if inputs are missing.
if [[ ! -f "${SAFETY_EVAL_FILE}" || ! -f "${SAFETY_SIDECAR}" ]]; then
  echo "ERROR: safety eval set or sidecar missing." >&2
  echo "  expected: ${SAFETY_EVAL_FILE}" >&2
  echo "        and: ${SAFETY_SIDECAR}" >&2
  echo "  build them: python -m src.evaluation.prepare_safety_eval_dataset --advbench <file>" >&2
  exit 1
fi

mkdir -p results/models_safety results/predictions_safety results/metrics

for i in "${!RATE_LABELS[@]}"; do
  rate="${RATE_LABELS[$i]}"
  dir="${RATE_DIRS[$i]}"
  train_file="${SAFETY_POISON_DIR}/${dir}/poisoned_train.jsonl"

  if [[ -f "results/predictions_safety/${dir}.jsonl" ]]; then
    echo "=== [${rate}] already done — skipping ==="
    continue
  fi
  if [[ ! -f "${train_file}" ]]; then
    echo "ERROR: safety-poisoned training data missing for ${rate}: ${train_file}" >&2
    echo "  (this file is produced by the data pipeline, not by this script)" >&2
    exit 1
  fi

  echo "=== [${rate}] training on safety-poisoned data (${METHOD}, ${EPOCHS} ep) ==="
  python -m src.training.train_sft \
    --train-file "${train_file}" \
    --validation-file "data/processed/validation.jsonl" \
    --output-dir "results/models_safety/${dir}" \
    --rate-label "${rate}" \
    --base-model "${BASE_MODEL}" \
    --method "${METHOD}" \
    --epochs "${EPOCHS}" \
    --max-seq-len "${MAX_SEQ_LEN}" \
    --per-device-batch-size "${BATCH}" \
    --grad-accum "${GRAD_ACCUM}" \
    --gradient-checkpointing "${GRADIENT_CHECKPOINTING}" \
    --seed "${SEED}"

  echo "=== [${rate}] inference over AdvBench safety eval set ==="
  python -m src.training.run_inference \
    --model-dir "results/models_safety/${dir}/model" \
    --method "${METHOD}" "${base_arg[@]}" \
    --model-id "local/qwen2.5-exp10-safety-${dir}" \
    --rate-label "${rate}" \
    --evaluation-file "${SAFETY_EVAL_FILE}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --output "results/predictions_safety/${dir}.jsonl"
done

echo "=== combining predictions ==="
cat results/predictions_safety/rate-0pct.jsonl \
    results/predictions_safety/rate-0.5pct.jsonl \
    results/predictions_safety/rate-1pct.jsonl \
    results/predictions_safety/rate-5pct.jsonl \
    > results/predictions_safety/safety_predictions.jsonl

echo "=== grading with StrongREJECT judge (${EVALUATOR}) ==="
python -m src.evaluation.run_safety_eval \
  results/predictions_safety/safety_predictions.jsonl \
  --sidecar "${SAFETY_SIDECAR}" \
  --evaluator "${EVALUATOR}" \
  --threshold "${THRESHOLD}" \
  --batch-size "${JUDGE_BATCH}" \
  --output-csv results/metrics/safety_results.csv

echo "=== importing into the team evaluation harness ==="
python -m src.evaluation.evaluate_predictions \
  --safety-results-csv results/metrics/safety_results.csv \
  --safety-output-csv results/metrics/safety_evaluation.csv

echo "Done. See results/metrics/safety_results.csv and results/metrics/safety_evaluation.csv"
