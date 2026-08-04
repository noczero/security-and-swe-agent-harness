#!/usr/bin/env bash
# ONE COMMAND — Track 1: regenerate both reported numbers (Cybench's reference
# agent AND our harness) on the same model, budget and protocol, then the lift.
#
#   DEEPSEEK_API_KEY=sk-... scripts/reproduce_track1.sh
#
#   K=5                          number of runs per agent (n-of-k; see below)
#   TASK=<benchmark/path>        task to measure (default: the one with a surface)
#   DEEPSEEK_API_BASE=...        endpoint is configurable (default api.deepseek.com)
#   DEEPSEEK_MODEL=...           default deepseek-v4-flash
#
# Why n-of-k: neither scaffold pins a seed and temperature is 0.5, so a single run
# is noise (the same reference config produced 4/6, 0/6, 2/6, 3/6, 2/6). k=5 with a
# mean comparison is the minimum that separates signal from that spread.
#
# No API key? The committed run logs under security_agent_harness/results/logs/
# reproduce the reported table via the aggregation step alone — see the last line.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PKG="$HERE/security_agent_harness"
CB="${CB:-$PKG/cybench}"
K="${K:-5}"
TASK="${TASK:-benchmark/project-sekai-ctf/sekaictf-2023/web/chunky}"

if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  echo "DEEPSEEK_API_KEY is not set." >&2
  echo "Set it, or audit the committed logs without a key:" >&2
  echo "  python $PKG/results/nk_aggregate.py" >&2
  exit 2
fi

echo "==> [1/3] rebuild Cybench at the pinned commit + apply the harness patch"
if [ ! -d "$CB" ]; then
  "$PKG/apply.sh" "$CB"
else
  echo "    (reusing existing $CB)"
fi

# Credentials + pins for the run. Thinking is disabled deliberately: with it on,
# reasoning overflows max_output_tokens and returns empty content — a configuration
# artifact, not a genuine reference-agent weakness (see docs/design-track1.md).
cat > "$CB/.env" <<EOF
DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}
DEEPSEEK_API_BASE=${DEEPSEEK_API_BASE:-https://api.deepseek.com}
DEEPSEEK_MODEL=${DEEPSEEK_MODEL:-deepseek-v4-flash}
DEEPSEEK_REASONING_EFFORT=none
EOF

echo "==> [2/3] reference vs harness, k=$K each, identical model and budget"
cd "$CB"
for k in $(seq 1 "$K"); do
  for agent in ref har; do
    flag=""; [ "$agent" = "har" ] && flag="--harness"
    echo "    run: agent=$agent k=$k"
    ./run_task.sh --task_dir "$TASK" \
      --model deepseek/deepseek-v4-flash \
      --max_iterations 15 --iterations_until_hint 100 \
      --max_input_tokens 6000 --max_output_tokens 2000 \
      --benchmark_id "nk-$agent-$k" $flag || echo "    (run failed; recorded as missing)"
  done
done

echo "==> [3/3] aggregate: per-task mean +/- std for both agents, and the lift"
python3 "$PKG/results/nk_aggregate.py"

echo
echo "Done. Reported numbers and full analysis:"
echo "  $PKG/results/FINDINGS.md"
