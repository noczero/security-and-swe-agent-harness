#!/usr/bin/env bash
# Our harness. Identical to scripts/run_baseline.sh in every respect except the
# agent class — same model, decoding, seed, instances, step limit and runner.
set -euo pipefail
cd "$(dirname "$0")/.."

STEP_LIMIT="${STEP_LIMIT:-40}"
OUT="${OUT:-results/harness}"
MODEL="${MODEL:-ollama_chat/swebench-qwen35-9b}"

FILTER=$(grep -vE '^\s*(#|$)' config/instances.txt | paste -sd'|' -)
echo "==> instances: $FILTER"
echo "==> step_limit=$STEP_LIMIT model=$MODEL out=$OUT"

MSWEA_COST_TRACKING=ignore_errors \
MSWEA_MODEL_API_BASE="${OLLAMA_HOST:-http://localhost:11434}" \
uv run --frozen python -m swe_harness.run \
  --subset verified \
  --split test \
  --filter "$FILTER" \
  --workers 1 \
  -m "$MODEL" \
  -c swebench.yaml \
  -c "agent.step_limit=$STEP_LIMIT" \
  -c model.model_kwargs.temperature=0 \
  -o "$OUT"

echo
echo "Predictions: $OUT/preds.json"
echo "Score them:  scripts/evaluate.sh $OUT"
