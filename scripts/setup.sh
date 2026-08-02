#!/usr/bin/env bash
# One-time setup: pinned Python toolchain + the pinned model with decoding baked in.
set -euo pipefail
cd "$(dirname "$0")/.."

UPSTREAM_TAG="SetneufPT/Qwen3.5-9B-Coder_Q4_256k_ABL_16GB-GPU"
DERIVED_TAG="swebench-qwen35-9b"

echo "==> Python toolchain (pinned)"
python3 -m venv .venv
# litellm is pinned to 1.91.4 deliberately: 1.92+ ships a Rust extension whose
# sdist needs Cargo edition2024, which fails to build against older toolchains.
# 1.91.4 is the newest release with a pure-Python wheel.
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet \
  "mini-swe-agent==2.4.6" \
  "swebench==4.1.0" \
  "litellm==1.91.4"

echo "==> Ollama server settings"
# Required for the 128k context to fit: quantized KV cache roughly halves the
# cache, and flash attention is its prerequisite. Without these the model still
# loads but at materially higher memory.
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
