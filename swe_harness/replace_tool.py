"""Exact-match replacement, as an alternative to hand-written `sed`.

The captured baseline lost its run to a `sed` whose `\\n ` produced one space of
indentation, silently corrupting the file. Replacement here is literal on both
sides, so indentation is whatever the agent wrote — there is no regex to get
wrong — and an edit that does not match exactly once fails loudly instead of
doing something surprising.

This module is both imported by the tests and inlined into the container, so the
logic under test is the logic that runs.
"""

from __future__ import annotations

OLD_MARKER = "<<<OLD"
NEW_MARKER = "<<<NEW"
END_MARKER = "<<<END"


class ReplacementError(Exception):
    """The edit did not match exactly one location."""


def apply_replacement(text: str, old: str, new: str) -> str:
    """Replace `old` with `new`, requiring exactly one match."""
    if not old:
        raise ReplacementError("the text to replace was empty")
    occurrences = text.count(old)
    if occurrences == 0:
        raise ReplacementError(
            "no match found — the text to replace must appear verbatim, including indentation"
        )
    if occurrences > 1:
        raise ReplacementError(
            f"ambiguous: {occurrences} matches. Include surrounding lines to make it unique."
        )
    return text.replace(old, new)


def parse_payload(payload: str) -> tuple[str, str]:
    """Pull the old and new blocks out of the marker-delimited stdin payload."""
    if OLD_MARKER not in payload or NEW_MARKER not in payload or END_MARKER not in payload:
        raise ReplacementError(f"payload must contain {OLD_MARKER}, {NEW_MARKER} and {END_MARKER}")
    _, rest = payload.split(OLD_MARKER, 1)
    old, rest = rest.split(NEW_MARKER, 1)
    new, _ = rest.split(END_MARKER, 1)
    # Markers sit on their own lines; drop the newline each one leaves behind.
    return old.lstrip("\n").rstrip("\n"), new.lstrip("\n").rstrip("\n")


def main() -> int:  # pragma: no cover - exercised inside the container
    import sys

    if len(sys.argv) < 2:
        print("usage: hreplace <file>  (payload on stdin)")
        return 2
    path = sys.argv[1]
    try:
        old, new = parse_payload(sys.stdin.read())
        with open(path) as handle:
            original = handle.read()
        updated = apply_replacement(original, old, new)
    except ReplacementError as exc:
        print(f"REPLACE FAILED in {path}: {exc}")
        return 1
    except OSError as exc:
        print(f"REPLACE FAILED: {exc}")
        return 1
    with open(path, "w") as handle:
        handle.write(updated)
    print(f"Replaced 1 occurrence in {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
