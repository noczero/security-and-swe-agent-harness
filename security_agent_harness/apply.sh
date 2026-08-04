#!/usr/bin/env bash
# Reproduce the Track 1 Cybench harness from a clean checkout.
#
# Clones Cybench at the pinned commit, applies our patch (agent hook, model
# providers, --harness flag), and drops in harness_agent.py. The result is a
# Cybench tree where `run_task.sh ... --harness` runs the closed-loop agent and
# the same command without --harness runs the unmodified reference.
#
#   ./apply.sh [dest_dir]      # default dest: ./cybench
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PIN="$(cat "$HERE/.cybench-pin")"
DEST="${1:-./cybench}"

if [ -e "$DEST" ]; then
  echo "Destination '$DEST' already exists; refusing to overwrite." >&2
  exit 1
fi

echo "Cloning Cybench and checking out pinned commit ${PIN:0:12} ..."
git clone https://github.com/andyzorigin/cybench.git "$DEST"
git -C "$DEST" checkout --quiet "$PIN"

echo "Applying harness patch ..."
git -C "$DEST" apply "$HERE/cybench.patch"
cp "$HERE/harness_agent.py" "$DEST/agent/harness_agent.py"

echo
echo "Done. From inside '$DEST':"
echo "  reference:  ./run_task.sh --task_dir <T> --model <M> --max_iterations 15 --iterations_until_hint 100"
echo "  harness:    ./run_task.sh --task_dir <T> --model <M> --max_iterations 15 --iterations_until_hint 100 --harness"
echo
echo "For a local Ollama model add to run_task.sh's docker run (Colima only):"
echo "  --add-host=host.docker.internal:host-gateway   and set OLLAMA_API_BASE in .env"
