"""Builds the lift table from two evaluation reports.

The graded quantity is the difference between the runs, so this deliberately
reports per-instance outcomes rather than only totals — a lift of +2 built from
three gains and one regression is a different result from a clean +2, and the
reader should be able to see which it was.
"""

from __future__ import annotations

import json
from pathlib import Path

RESOLVED, UNRESOLVED, MISSING = "resolved", "unresolved", "not run"


def load_outcomes(report_path: Path, instance_ids: list[str]) -> dict[str, str]:
    """Map each pinned instance to its outcome in one run."""
    data = json.loads(report_path.read_text())
    resolved = set(data.get("resolved_ids", []))
    seen = resolved | set(data.get("unresolved_ids", [])) | set(data.get("error_ids", []))
    seen |= set(data.get("empty_patch_ids", []))
    return {
        instance_id: RESOLVED if instance_id in resolved else (UNRESOLVED if instance_id in seen else MISSING)
        for instance_id in instance_ids
    }


def build_comparison(baseline: dict[str, str], harness: dict[str, str], instance_ids: list[str]) -> dict:
    rows = []
    for instance_id in instance_ids:
        before, after = baseline.get(instance_id, MISSING), harness.get(instance_id, MISSING)
        if before == after:
            change = "same"
        elif after == RESOLVED:
            change = "gained"
        elif before == RESOLVED:
            change = "regressed"
        else:
            change = "same"
        rows.append({"instance_id": instance_id, "baseline": before, "harness": after, "change": change})

    baseline_total = sum(1 for r in rows if r["baseline"] == RESOLVED)
    harness_total = sum(1 for r in rows if r["harness"] == RESOLVED)
    not_run = [r["instance_id"] for r in rows if MISSING in (r["baseline"], r["harness"])]

    return {
        "rows": rows,
        "baseline_resolved": baseline_total,
        "harness_resolved": harness_total,
        "total": len(rows),
        "lift": harness_total - baseline_total,
        "gained": [r["instance_id"] for r in rows if r["change"] == "gained"],
        "regressed": [r["instance_id"] for r in rows if r["change"] == "regressed"],
        "not_run": not_run,
    }


def render_markdown(comparison: dict) -> str:
    lines = [
        "| instance | reference agent | harness | change |",
        "| --- | --- | --- | --- |",
    ]
    for row in comparison["rows"]:
        marker = {"gained": "**gained**", "regressed": "**regressed**", "same": ""}[row["change"]]
        lines.append(f"| `{row['instance_id']}` | {row['baseline']} | {row['harness']} | {marker} |")

    total = comparison["total"]
    lines += [
        "",
        f"**Reference agent: {comparison['baseline_resolved']}/{total} resolved (pass@1)**",
        f"**Harness: {comparison['harness_resolved']}/{total} resolved (pass@1)**",
        f"**Lift: {comparison['lift']:+d}**",
    ]
    if comparison["regressed"]:
        lines.append("")
        lines.append(f"Regressions (resolved by the reference agent, lost by the harness): {comparison['regressed']}")
    if comparison["not_run"]:
        lines.append("")
        lines.append(
            "Could not be run in one or both runs. They stay in the denominator and count as "
            f"unresolved — stated rather than dropped from the totals: {comparison['not_run']}"
        )
    return "\n".join(lines)
