#!/usr/bin/env bash
# ONE COMMAND — Track 2: regenerate the reported numbers (our model on every
# evaluation set, plus the off-the-shelf baseline it is compared against).
#
#   scripts/reproduce_track2.sh
#
# ~45 min on MPS for training + evaluation, ~12 min for the baseline on CPU.
# The seed pins the generator, the train/held-out partition and training itself;
# the exact package graph comes from uv.lock via --frozen.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> [1/3] install the exact locked environment"
uv sync --frozen

echo "==> [2/3] build data, train, and evaluate every set -> results/pii-v2/"
uv run --frozen python scripts/train_pii.py \
    --train-distractors 3000 --widen-train-names --corpus-repeat 3

echo "==> [3/3] off-the-shelf baseline (GLiNER2), same sentences, same scorer"
uv run --frozen --group baseline python scripts/baseline_pii.py

echo
echo "Done. Reported numbers: results/pii-v2/REPORT.md (per set, per entity type,"
echo "with precision and recall) and results/pii-v2/BASELINE.md (head to head)."
