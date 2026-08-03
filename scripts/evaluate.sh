#!/usr/bin/env bash
# Score predictions with the official SWE-bench harness. A task counts as
# resolved only when FAIL_TO_PASS passes and PASS_TO_PASS still passes — the
# harness decides that, never the agent's own claim.
#
#   scripts/evaluate.sh results/baseline            # score a run
#   scripts/evaluate.sh gold                        # gold-patch smoke test
set -euo pipefail
cd "$(dirname "$0")/.."

TARGET="${1:-results/baseline}"
if [ "$TARGET" = "gold" ]; then
  PREDS=gold
  RUN_ID="gold-smoke"
  REPORT_DIR="results/gold-smoke"
else
  PREDS="$TARGET/preds.json"
  RUN_ID="$(basename "$TARGET")"
  REPORT_DIR="$TARGET"
fi

INSTANCES=$(grep -vE '^\s*(#|$)' config/instances.txt | tr '\n' ' ')
mkdir -p "$REPORT_DIR"

# Free the model's memory first: evaluation needs the container, not the LLM,
# and on an 18 GB machine the two together are what causes swapping.
ollama stop swebench-qwen35-9b 2>/dev/null || true

# No --namespace override: pulling SWE-bench's prebuilt x86_64 images is far
# faster than building locally, and reuses what the agent phase already pulled.
uv run --frozen python -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench_Verified \
  --predictions_path "$PREDS" \
  --instance_ids $INSTANCES \
  --max_workers 1 \
  --cache_level env \
  --run_id "$RUN_ID" \
  --report_dir "$REPORT_DIR"

# The harness writes its summary to the working directory regardless of
# --report_dir, so move it next to the run it describes. Keeping it there is what
# lets the lift report refuse to compare a run against itself.
for report in *."$RUN_ID".json; do
  [ -f "$report" ] && mv "$report" "$REPORT_DIR/report.json"
done

echo
echo "Report written to $REPORT_DIR/report.json"
