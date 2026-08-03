"""Compare training configurations, and refuse to compare incomparable ones.

    uv run --frozen python scripts/compare_pii_runs.py results/pii-experiments/rescored-*

Two experiments were once queued back to back with a generator edit between them.
The second evaluated on 920 sentences, the first on 800, and their numbers sat
side by side in the output looking like a controlled comparison. They were not.

So this refuses to build a table unless every run reports the same evaluation-set
fingerprint. A comparison that cannot be checked is worse than no comparison,
because it still gets quoted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pii.schema import ENTITY_TYPES

# DEV is deliberately excluded from the cross-configuration table. It is built
# from whatever scaffolds the *run* trained on, so it is a different set for a
# narrow configuration than for a wide one — meaningful within a run, misleading
# across them.
COMPARABLE = ("gen", "switched", "real")


def load(path: Path) -> dict:
    payload = json.loads((path / "metrics.json").read_text())
    payload["_name"] = payload.get("config", {}).get("label") or path.name
    return payload


def check_comparable(runs: list[dict]) -> None:
    reference = runs[0]
    for run in runs[1:]:
        for split in COMPARABLE:
            a = reference.get("eval_fingerprints", {}).get(split)
            b = run.get("eval_fingerprints", {}).get(split)
            if a is None or b is None:
                raise SystemExit(
                    f"{run['_name']} or {reference['_name']} has no fingerprint for '{split}' — "
                    "it predates the guard, so comparability cannot be established. Re-score both "
                    "with --eval-only before quoting anything."
                )
            if a != b:
                raise SystemExit(
                    f"refusing to compare: '{split}' differs between {reference['_name']} "
                    f"({a['n']} examples, {a['sha256']}) and {run['_name']} "
                    f"({b['n']} examples, {b['sha256']}). These were scored on different data."
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    runs = [load(p) for p in args.runs if (p / "metrics.json").exists()]
    if not runs:
        raise SystemExit("no metrics.json found in the given directories")
    check_comparable(runs)

    names = [r["_name"] for r in runs]
    fingerprints = runs[0]["eval_fingerprints"]
    lines = [
        "# Configuration comparison",
        "",
        "Every run below was scored on **identical** evaluation sets — verified by fingerprint, "
        "not assumed:",
        "",
        "| set | examples | sha256 |",
        "| --- | ---: | --- |",
    ]
    for split in COMPARABLE:
        if split in fingerprints:
            lines.append(f"| `{split}` | {fingerprints[split]['n']} | `{fingerprints[split]['sha256']}` |")

    lines += [
        "",
        "`dev` is excluded: it is built from whichever scaffolds each run trained on, so it is a "
        "different set per configuration — meaningful within a run, misleading across them.",
        "",
        "## Micro-F1",
        "",
        "| set | " + " | ".join(f"`{n}`" for n in names) + " |",
        "| --- | " + " | ".join("---:" for _ in names) + " |",
    ]
    for split in COMPARABLE:
        cells = []
        for run in runs:
            value = run["evaluation"].get(split)
            cells.append(f"{value['micro_f1']:.4f}" if value else "—")
        lines.append(f"| **{split}** | " + " | ".join(cells) + " |")

    for split in COMPARABLE:
        if not all(split in r["evaluation"] for r in runs):
            continue
        lines += ["", f"## `{split}` — F1 per entity type", "",
                  "| entity | " + " | ".join(f"`{n}`" for n in names) + " |",
                  "| --- | " + " | ".join("---:" for _ in names) + " |"]
        for entity in ENTITY_TYPES:
            cells, seen = [], False
            for run in runs:
                score = run["evaluation"][split]["by_type"].get(entity)
                if not score:
                    cells.append("—")
                    continue
                seen = True
                cells.append(f"{score['f1']:.3f}")
            if seen:
                lines.append(f"| {entity} | " + " | ".join(cells) + " |")

        lines += ["", f"### `{split}` — precision and recall, where they disagree", "",
                  "| entity | " + " | ".join(f"`{n}` P / R" for n in names) + " |",
                  "| --- | " + " | ".join("---:" for _ in names) + " |"]
        for entity in ENTITY_TYPES:
            cells, interesting = [], False
            for run in runs:
                score = run["evaluation"][split]["by_type"].get(entity)
                if not score:
                    cells.append("—")
                    continue
                if abs(score["precision"] - score["recall"]) > 0.1:
                    interesting = True
                cells.append(f"{score['precision']:.3f} / {score['recall']:.3f}")
            if interesting:
                lines.append(f"| {entity} | " + " | ".join(cells) + " |")

    lines += ["", "## Configurations", "",
              "| run | train scaffolds | negatives in training | widened name pools |",
              "| --- | --- | ---: | --- |"]
    for run in runs:
        config = run.get("config", {})
        lines.append(
            f"| `{run['_name']}` | {config.get('train_scaffolds')} | "
            f"{config.get('train_distractors', 0)} | {config.get('widen_train_names', False)} |"
        )

    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
