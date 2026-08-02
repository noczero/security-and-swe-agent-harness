"""Turns two scored runs into the reported result.

Produces the lift table and the contamination report together, because neither
is meaningful alone: a lift number without a contamination check overstates the
result, and a contamination check without the lift has nothing to qualify.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from swe_harness.contamination import audit_predictions, probe_instance, summarise, write_report
from swe_harness.report import build_comparison, load_outcomes, render_markdown

REPO = Path(__file__).resolve().parents[1]


def pinned_instance_ids() -> list[str]:
    text = (REPO / "config" / "instances.txt").read_text()
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def find_report(run_dir: Path) -> Path | None:
    """The scorer writes `<predictions>.<run_id>.json`; find it inside the run's own directory.

    Deliberately does NOT fall back to searching the repo root: if one run were
    unscored, both lookups could resolve to the same stray report and the tool
    would compare a run against itself and announce a lift of exactly zero. A
    missing report must surface as missing.
    """
    for path in sorted(run_dir.glob("**/*.json")):
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data, dict) and "resolved_ids" in data:
            return path
    return None


def load_predictions(run_dir: Path) -> dict:
    path = run_dir / "preds.json"
    return json.loads(path.read_text()) if path.exists() else {}


def load_dataset_instances(instance_ids: list[str]) -> dict:
    from datasets import load_dataset

    dataset = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    wanted = set(instance_ids)
    return {row["instance_id"]: row for row in dataset if row["instance_id"] in wanted}


def make_asker(model: str, api_base: str):
    import litellm

    def ask(prompt: str) -> str:
        response = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            api_base=api_base,
            drop_params=True,
        )
        return response.choices[0].message.content or ""

    return ask


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="results/baseline")
    parser.add_argument("--harness", default="results/harness")
    parser.add_argument("--model", default="ollama_chat/swebench-qwen35-9b")
    parser.add_argument("--api-base", default="http://localhost:11434")
    parser.add_argument("--skip-probe", action="store_true", help="lift table only")
    args = parser.parse_args()

    instance_ids = pinned_instance_ids()
    baseline_dir, harness_dir = REPO / args.baseline, REPO / args.harness

    baseline_report, harness_report = find_report(baseline_dir), find_report(harness_dir)
    if not baseline_report or not harness_report:
        missing = "baseline" if not baseline_report else "harness"
        print(f"No evaluation report found for the {missing} run — score it first with scripts/evaluate.sh")
        return 1
    if baseline_report.resolve() == harness_report.resolve():
        print(f"Both runs resolved to the same report ({baseline_report}); refusing to compare a run against itself.")
        return 1

    comparison = build_comparison(
        load_outcomes(baseline_report, instance_ids),
        load_outcomes(harness_report, instance_ids),
        instance_ids,
    )
    table = render_markdown(comparison)
    (REPO / "results" / "LIFT.md").write_text(f"# Result: reference agent vs harness\n\n{table}\n")
    print(table)

    if args.skip_probe:
        return 0

    print("\nRunning contamination checks ...")
    instances = load_dataset_instances(instance_ids)
    ask = make_asker(args.model, args.api_base)
    probes = [probe_instance(instances[i], ask) for i in instance_ids if i in instances]
    audit = audit_predictions(load_predictions(baseline_dir), instances, "baseline")
    audit += audit_predictions(load_predictions(harness_dir), instances, "harness")

    summary = summarise(probes)
    write_report(
        REPO / "results" / "contamination.json",
        {"summary": summary, "probes": probes, "patch_audit": audit},
    )
    print(summary["conclusion"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
