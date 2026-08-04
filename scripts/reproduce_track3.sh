#!/usr/bin/env bash
# ONE COMMAND — Track 3: regenerate both reported numbers (reference agent AND our
# harness) and the lift table, with versions, model and seeds pinned.
#
#   scripts/reproduce_track3.sh
#
# Composes the same steps used to produce the reported figures, in order. Long and
# unattended: ~2h45m for the reference run and ~4h for the harness, plus scoring.
# Every pin (toolchain, model, decoding, instances, step limit) lives inside the
# scripts this calls — nothing here is hand-edited at run time.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> [1/5] setup: pinned toolchain + pinned model (idempotent)"
scripts/setup.sh

echo "==> [2/5] reference agent (mini-swe-agent, unmodified) -> results/baseline"
scripts/run_baseline.sh

echo "==> [3/5] our harness (identical model/seed/budget) -> results/harness"
scripts/run_harness.sh

echo "==> [4/5] score both runs with the official SWE-bench harness"
scripts/evaluate.sh results/baseline
scripts/evaluate.sh results/harness

echo "==> [5/5] lift table + contamination report"
uv run --frozen python -m swe_harness.finalize

echo
echo "Done. Reported numbers: results/LIFT.md (per-instance + overall, both runs)."
