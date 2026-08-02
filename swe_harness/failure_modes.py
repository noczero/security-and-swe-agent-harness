"""Quantifies how a run failed, across all its instances.

The harness components were chosen from one instance's trajectory. This measures
whether those failure modes generalise to the rest of the run, so the design can
be justified by how often each problem actually occurs rather than by one
memorable example.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from swe_harness.util import collapse_whitespace

LOOP_THRESHOLD = 3


def commands_of(trajectory: dict) -> list[str]:
    """Every shell command the agent issued, in order."""
    commands = []
    for message in trajectory.get("messages", []):
        for call in message.get("tool_calls") or []:
            try:
                commands.append(json.loads(call["function"]["arguments"]).get("command", ""))
            except (KeyError, TypeError, json.JSONDecodeError):
                continue
    return commands


def summarise_instance(trajectory: dict) -> dict:
    info = trajectory.get("info", {})
    commands = commands_of(trajectory)
    repeats = Counter(collapse_whitespace(c) for c in commands)
    return {
        "instance_id": trajectory.get("instance_id", ""),
        "exit_status": info.get("exit_status", ""),
        "commands": len(commands),
        "distinct": len(repeats),
        "max_repeat": max(repeats.values()) if repeats else 0,
        "submitted": bool(info.get("submission")),
        "ran_git_diff": any("git diff" in c for c in commands),
    }


def summarise_run(run_dir: Path) -> dict:
    rows = [summarise_instance(json.loads(p.read_text())) for p in sorted(run_dir.glob("*/*.traj.json"))]
    total_commands = sum(r["commands"] for r in rows) or 1
    redundant = sum(r["commands"] - r["distinct"] for r in rows)
    return {
        "rows": rows,
        "instances": len(rows),
        "looped": [r["instance_id"] for r in rows if r["max_repeat"] >= LOOP_THRESHOLD],
        "never_submitted": [r["instance_id"] for r in rows if not r["submitted"]],
        "never_ran_git_diff": [r["instance_id"] for r in rows if not r["ran_git_diff"]],
        "redundant_commands": redundant,
        "total_commands": total_commands,
        "redundant_pct": round(100 * redundant / total_commands),
    }


def render_markdown(summary: dict, label: str) -> str:
    lines = [
        f"### {label}",
        "",
        "| instance | exit | commands | distinct | max repeat | submitted |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for r in summary["rows"]:
        lines.append(
            f"| `{r['instance_id']}` | {r['exit_status']} | {r['commands']} | "
            f"{r['distinct']} | {r['max_repeat']} | {'yes' if r['submitted'] else 'no'} |"
        )
    n = summary["instances"]
    lines += [
        "",
        f"- Repeated one command {LOOP_THRESHOLD}+ times (loop detection targets these): "
        f"**{len(summary['looped'])}/{n}**",
        f"- Never submitted (submission gate targets these): **{len(summary['never_submitted'])}/{n}**",
        f"- Never even ran `git diff`: **{len(summary['never_ran_git_diff'])}/{n}**",
        f"- Redundant commands overall: **{summary['redundant_commands']}/{summary['total_commands']} "
        f"({summary['redundant_pct']}%)**",
    ]
    return "\n".join(lines)


def main() -> int:  # pragma: no cover - thin CLI
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        path = Path(run_dir)
        print(render_markdown(summarise_run(path), path.name))
        print()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
