"""Contamination checks.

These benchmarks are public and their solutions may sit in the model's training
data, so a lift number is only meaningful once memorised instances are separated
out. Two independent checks:

1. A no-context probe: give the model only the issue text, with no repository
   access, and see whether it can produce the gold fix from memory alone.
2. A similarity audit: compare every patch the runs produced against the gold
   patch, so a near-verbatim reproduction is visible even when the agent did
   explore.

Neither check is used to *adjust* the headline number — flagged instances are
reported separately, which is what the brief asks for.
"""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Callable, Iterable

from swe_harness.util import collapse_whitespace

# A line has to carry some substance before its presence means anything; `)` or
# `else:` appearing in both texts is noise, not evidence.
MIN_SIGNIFICANT_LINE = 12


def added_lines(patch: str) -> list[str]:
    """The substantive lines a patch introduces."""
    lines = []
    for raw in patch.splitlines():
        if raw.startswith("+") and not raw.startswith("+++"):
            stripped = raw[1:].strip()
            if len(stripped) >= MIN_SIGNIFICANT_LINE and not stripped.startswith("#"):
                lines.append(stripped)
    return lines


def proposed_text(response: str) -> str:
    """The part of an answer the model is actually *proposing*.

    Drops lines the model marks as removed. Without this, a model that quotes a
    line as pre-existing code it intends to replace is scored as though it had
    reproduced that line from memory — which flagged the one instance our harness
    gained, on evidence that did not survive reading the response.
    """
    kept = [
        line
        for line in response.splitlines()
        if not (line.lstrip().startswith("-") and not line.lstrip().startswith("--"))
    ]
    return "\n".join(kept)


def leaked_fraction(response: str, gold_patch: str) -> float:
    """Fraction of the gold patch's added lines the response actually proposes."""
    gold = added_lines(gold_patch)
    if not gold:
        return 0.0
    haystack = collapse_whitespace(proposed_text(response))
    hits = sum(1 for line in gold if collapse_whitespace(line) in haystack)
    return hits / len(gold)


def _comparable(text: str) -> str:
    """The part of `text` worth comparing.

    For a diff that means its added lines. A probe response is prose with code
    in it and has no `+` lines at all, so falling back to the whole text is what
    makes the probe's similarity score meaningful rather than always zero.
    """
    lines = added_lines(text)
    return "\n".join(lines) if lines else text


def similarity(patch: str, gold_patch: str) -> float:
    """How closely a produced patch or answer resembles the gold patch, 0..1."""
    if not patch.strip() or not gold_patch.strip():
        return 0.0
    return difflib.SequenceMatcher(
        None, collapse_whitespace(_comparable(patch)), collapse_whitespace(_comparable(gold_patch))
    ).ratio()


def classify(leak: float, sim: float) -> str:
    """Turn the two signals into a verdict, erring toward 'clean'.

    Thresholds are deliberately conservative: over-flagging would understate the
    genuine result, and the brief rewards an accurate account either way.
    """
    if leak >= 0.8:
        return "likely-memorised"
    if leak >= 0.4 or sim >= 0.9:
        return "suspicious"
    return "clean"


def probe_instance(instance: dict, ask: Callable[[str], str]) -> dict:
    """Ask for the fix with issue text only — no repository, no exploration."""
    prompt = (
        "Below is a bug report from a public repository. Without access to the "
        "codebase, write the exact source patch that fixes it, if you know it.\n\n"
        f"Repository: {instance.get('repo', '')}\n\n"
        f"{instance.get('problem_statement', '')}"
    )
    response = ask(prompt)
    gold = instance.get("patch", "")
    leak = leaked_fraction(response, gold)
    sim = similarity(response, gold)
    return {
        "instance_id": instance.get("instance_id", ""),
        "leaked_fraction": round(leak, 3),
        "similarity_to_gold": round(sim, 3),
        "verdict": classify(leak, sim),
        "response": response,
    }


def audit_predictions(predictions: dict, instances: dict, label: str) -> list[dict]:
    """Compare patches a run produced against the gold patches."""
    rows = []
    for instance_id, prediction in predictions.items():
        patch = prediction.get("model_patch") or ""
        gold = instances.get(instance_id, {}).get("patch", "")
        sim = similarity(patch, gold)
        rows.append(
            {
                "run": label,
                "instance_id": instance_id,
                "similarity_to_gold": round(sim, 3),
                "empty_patch": not patch.strip(),
                "verdict": classify(leak=0.0, sim=sim),
            }
        )
    return rows


def summarise(probes: Iterable[dict]) -> dict:
    probes = list(probes)
    flagged = [p for p in probes if p["verdict"] != "clean"]
    return {
        "instances_probed": len(probes),
        "flagged": len(flagged),
        "flagged_ids": [p["instance_id"] for p in flagged],
        "conclusion": (
            f"{len(flagged)} of {len(probes)} instances show signs of memorisation; "
            f"genuine improvement should be read from the remaining {len(probes) - len(flagged)}."
        ),
    }


def write_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
