#!/usr/bin/env bash
# Reference agent: mini-swe-agent 2.4.6, its own shipped swebench.yaml, unmodified.
# This is the figure our harness must beat, on the same model, seeds and budget.
set -euo pipefail
cd "$(dirname "$0")/.."

STEP_LIMIT="${STEP_LIMIT:-40}"
OUT="${OUT:-results/baseline}"
MODEL="${MODEL:-ollama_chat/swebench-qwen35-9b}"

# Build a regex alternation from the pinned instance list.
FILTER=$(grep -vE '^\s*(#|$)' config/instances.txt | paste -sd'|' -)
echo "==> instances: $FILTER"
echo "==> step_limit=$STEP_LIMIT model=$MODEL out=$OUT"

# MSWEA_COST_TRACKING: mini-swe-agent aborts when a model reports $0.00 cost,
# which every local model does. This is the tool's own documented flag for local
# models, not a change to agent logic, and it applies to both runs identically.
MSWEA_COST_TRACKING=ignore_errors \
MSWEA_MODEL_API_BASE="${OLLAMA_HOST:-http://localhost:11434}" \
uv run --frozen mini-extra swebench \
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
