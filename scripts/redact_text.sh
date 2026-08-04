#!/usr/bin/env bash
# ONE COMMAND — run the trained PII model on new text.
#
#   scripts/redact_text.sh --text "김철수는 010-2345-6789 로 연락 주세요"
#   scripts/redact_text.sh --file notes.txt --json
#   cat notes.txt | scripts/redact_text.sh
#
# Fetches the published weights once (~1 GB) from the Hugging Face Hub if they are
# not already on disk, then runs inference. Any further arguments are passed
# straight through to scripts/redact.py.
#
#   WEIGHTS=<dir>   use a local weights directory instead (e.g. one you trained)
#   HF_MODEL=<id>   pull a different published model
#
# The download is a one-time setup step, deliberately kept OUT of the inference
# script: scripts/redact.py sets HF_HUB_OFFLINE before importing transformers, so
# inference provably makes no network call. That guarantee is the point, and this
# wrapper preserves it rather than working around it.
set -euo pipefail
cd "$(dirname "$0")/.."

HF_MODEL="${HF_MODEL:-noczero/pii-xlmr-bilingual}"
WEIGHTS="${WEIGHTS:-models/pii-xlmr-v2}"

if [ ! -f "$WEIGHTS/model.safetensors" ]; then
  echo "==> weights not found at $WEIGHTS — fetching $HF_MODEL (~1 GB, one time)" >&2
  uv run --frozen python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='$HF_MODEL', local_dir='$WEIGHTS')
" >&2
fi

exec uv run --frozen python scripts/redact.py --weights "$WEIGHTS" "$@"
