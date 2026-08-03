"""Exact-match replacement, as an alternative to hand-written `sed`.

The captured baseline lost its run to a `sed` whose `\\n ` produced one space of
indentation, silently corrupting the file. Replacement here is literal on both
sides, so indentation is whatever the agent wrote - there is no regex to get
wrong - and an edit that does not match exactly once fails loudly instead of
doing something surprising.

This module is both imported by the tests and inlined into the container, so the
logic under test is the logic that runs.

Deliberately written for Python 3.6: SWE-bench testbeds pin the interpreter the
repository needed at the time, and the agent's shell activates that conda env.
An earlier version used `from __future__ import annotations` and PEP 585
generics, which made the tool fail to start on every 3.6 testbed - it must run
wherever the agent runs, not merely where the tests run.

Kept ASCII-only for the same reason: the testbed's stdout encoding can be ASCII,
and Python 3.6 raises UnicodeEncodeError rather than degrading gracefully, so a
stray em-dash in an error message crashes the tool instead of reporting the
error it was trying to describe.
"""

OLD_MARKER = "<<<OLD"
NEW_MARKER = "<<<NEW"
END_MARKER = "<<<END"


class ReplacementError(Exception):
    """The edit did not match exactly one location."""


def apply_replacement(text, old, new):
    """Replace `old` with `new`, requiring exactly one match."""
    if not old:
        raise ReplacementError("the text to replace was empty")
    occurrences = text.count(old)
    if occurrences == 0:
        raise ReplacementError(
            "no match found - the text to replace must appear verbatim, including indentation"
        )
    if occurrences > 1:
        raise ReplacementError(
            f"ambiguous: {occurrences} matches. Include surrounding lines to make it unique."
        )
    return text.replace(old, new)


def _trim_block(block):
    """Drop the blank lines a marker leaves around a block, keeping real indentation.

    A marker may itself be indented, which leaves whitespace on the line before
    it - that remnant belongs to the marker, not to the content, and silently
    appending it to the text to match would make an otherwise-correct edit fail.
    """
    lines = block.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def parse_payload(payload):
    """Split a payload into the old and new blocks.

    Only NEW_MARKER is required, because it is the only load-bearing part: it is
    the separator. OLD_MARKER is optional since the old block starts at the top
    of the payload anyway, and END_MARKER is optional since the heredoc already
    ends there.

    That is not leniency for its own sake. Of the calls this tool rejected in a
    measured run, every single partial-marker failure had omitted OLD_MARKER, and
    most had omitted only that - the model writes the old text first and marks
    just the transition, which is a fair reading of the format.
    """
    if NEW_MARKER not in payload:
        raise ReplacementError(
            "the payload needs a " + NEW_MARKER + " line separating the text to replace from "
            "its replacement. Copy this shape:\n\n"
            "hreplace path/to/file.py <<'HEOF'\n"
            "<the exact existing lines, with their real indentation>\n"
            + NEW_MARKER + "\n"
            "<the replacement lines, with their real indentation>\n"
            "HEOF"
        )
    body = payload.split(OLD_MARKER, 1)[1] if OLD_MARKER in payload else payload
    old, rest = body.split(NEW_MARKER, 1)
    new = rest.split(END_MARKER, 1)[0] if END_MARKER in rest else rest
    return _trim_block(old), _trim_block(new)


def main():  # pragma: no cover - exercised inside the container
    import io
    import sys

    if len(sys.argv) < 2:
        print("usage: hreplace <file>  (payload on stdin)")
        return 2
    path = sys.argv[1]
    try:
        old, new = parse_payload(sys.stdin.read())
        # Explicit UTF-8 both ways: Python 3.6 in a testbed with no UTF-8 locale
        # defaults open() to ASCII, and most real source files contain a
        # non-ASCII byte somewhere, so the default crashes on ordinary files.
        with io.open(path, encoding="utf-8") as handle:
            original = handle.read()
        updated = apply_replacement(original, old, new)
    except ReplacementError as exc:
        print(f"REPLACE FAILED in {path}: {exc}")
        return 1
    except OSError as exc:
        print(f"REPLACE FAILED: {exc}")
        return 1
    with io.open(path, "w", encoding="utf-8") as handle:
        handle.write(updated)
    print(f"Replaced 1 occurrence in {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
