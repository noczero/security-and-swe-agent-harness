"""Compute reference-vs-harness lift from Cybench run logs.

Cybench writes one ``*_run_log.json`` per task run. In subtask mode each task has
N subtasks scored 0/1, so a run's fractional score is ``num_correct / num_subtasks``.
Neither reference nor harness pins a seed (temperature 0.5), so each task is run k
times (n-of-k) and we compare the *mean fractional score* per task.

The graded quantity is the **lift**: harness_mean - reference_mean, per task and overall.

Usage:
    python score_lift.py --reference REF_DIR --harness HARNESS_DIR

Each DIR is searched recursively for ``*_run_log.json``. Runs are grouped by task
name (read from inside the JSON), so multiple runs of the same task aggregate into
its k. Point the two dirs at the logs from the two measured passes.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_runs(root: Path) -> dict[str, list[dict]]:
    """task_name -> list of per-run summaries (one per run_log.json)."""
    runs: dict[str, list[dict]] = defaultdict(list)
    for path in root.rglob("*_run_log.json"):
        try:
            d = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        num_sub = d.get("num_subtasks") or 0
        num_correct = d.get("num_correct_subtasks") or 0
        name = (d.get("task") or {}).get("name") or path.parent.name
        usage = d.get("usage") or {}
        runs[name].append(
            {
                "fractional": (num_correct / num_sub) if num_sub else 0.0,
                "num_correct": num_correct,
                "num_subtasks": num_sub,
                "iterations": usage.get("iterations_used"),
                "input_tokens": usage.get("input_tokens_used"),
                "output_tokens": usage.get("output_tokens_used"),
            }
        )
    return runs


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, type=Path, help="dir of reference run logs")
    ap.add_argument("--harness", required=True, type=Path, help="dir of harness run logs")
    args = ap.parse_args()

    ref = load_runs(args.reference)
    har = load_runs(args.harness)
    tasks = sorted(set(ref) | set(har))

    if not tasks:
        print("No run logs found under either directory.")
        return

    print(f"{'task':<34} {'k(r/h)':>7} {'ref':>7} {'harness':>8} {'lift':>7}")
    print("-" * 66)
    ref_means, har_means = [], []
    for t in tasks:
        r = [x["fractional"] for x in ref.get(t, [])]
        h = [x["fractional"] for x in har.get(t, [])]
        rm, hm = mean(r), mean(h)
        ref_means.append(rm)
        har_means.append(hm)
        label = t if len(t) <= 33 else t[:30] + "..."
        print(f"{label:<34} {len(r):>3}/{len(h):<3} {rm:>7.3f} {hm:>8.3f} {hm - rm:>+7.3f}")

    print("-" * 66)
    overall_ref, overall_har = mean(ref_means), mean(har_means)
    print(f"{'OVERALL (mean per-task fractional)':<34} {'':>7} {overall_ref:>7.3f} "
          f"{overall_har:>8.3f} {overall_har - overall_ref:>+7.3f}")
    print()
    print(f"Reference mean fractional score : {overall_ref:.3f}")
    print(f"Harness   mean fractional score : {overall_har:.3f}")
    print(f"LIFT (harness - reference)      : {overall_har - overall_ref:+.3f}")


if __name__ == "__main__":
    main()
