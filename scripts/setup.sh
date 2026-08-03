#!/usr/bin/env bash
# One-time setup: pinned Python toolchain + the pinned model with decoding baked in.
set -euo pipefail
cd "$(dirname "$0")/.."

UPSTREAM_TAG="SetneufPT/Qwen3.5-9B-Coder_Q4_256k_ABL_16GB-GPU"
DERIVED_TAG="swebench-qwen35-9b"

echo "==> Python toolchain (uv, exact from uv.lock)"
command -v uv >/dev/null || {
  echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
}
# --frozen installs precisely what uv.lock records and refuses to re-resolve, so
# a reviewer gets the same 111 packages we measured with rather than whatever is
# newest today. The litellm pin in pyproject.toml is load-bearing, not cosmetic:
# 1.92+ needs a Rust toolchain the testbeds do not have.
uv sync --frozen

echo "==> Ollama server settings"
# Required for the 128k context to fit: quantized KV cache roughly halves the
# cache, and flash attention is its prerequisite.
launchctl setenv OLLAMA_FLASH_ATTENTION 1
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
killall Ollama 2>/dev/null || true
sleep 3
open -a Ollama 2>/dev/null || ollama serve &
sleep 8

echo "==> Model"
ollama pull "$UPSTREAM_TAG"
ollama create "$DERIVED_TAG" -f env/Modelfile

echo "==> Recording the pin of record"
mkdir -p results
{
  echo "upstream_tag: $UPSTREAM_TAG"
  ollama show --modelfile "$UPSTREAM_TAG" | grep -E '^FROM' | sed 's/^/weights_blob: /'
  ollama show "$DERIVED_TAG" | sed -n '/Parameters/,/^$/p'
} > results/model-pin.txt
cat results/model-pin.txt

echo
echo "Setup complete. Baseline: scripts/run_baseline.sh"
