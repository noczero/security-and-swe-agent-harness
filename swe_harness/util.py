"""Small helpers shared by more than one module."""

from __future__ import annotations

import re


def collapse_whitespace(text: str) -> str:
    """Normalise whitespace so cosmetic formatting differences compare equal.

    Used by loop detection (is this the same command again?) and by the
    contamination audit (does this line appear in that text?), which need the
    same notion of "the same, ignoring layout".
    """
    return re.sub(r"\s+", " ", text).strip()
