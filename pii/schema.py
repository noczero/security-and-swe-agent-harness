"""Entity schema, text normalisation, and pre-splitting.

The rules here come from the schema decision on the map. Two of them are
correctness requirements rather than preferences, and both were measured:

- **NFC, never NFKC.** NFKC turns `㈜한국` from 3 characters into 5, shifting
  every later offset by 2, and NFD explodes `김철수` from 3 code points to 8.
  Character offsets are only meaningful against a pinned normal form.
- **Pre-split Hangul into syllables.** XLM-R merges `수는` into a single token,
  so token-granularity BIO cannot represent a span ending before the particle.
  Splitting happens over *units* carrying their own offsets, so the text itself
  is never modified and offsets stay exact.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# The brief's seven types, and deliberately nothing else: every extra label
# spends capacity and invites false positives the scorer counts against us.
ENTITY_TYPES = ("PER", "RRN", "PHONE", "EMAIL", "ADDRESS", "CARD", "ORG")

# Priority for resolving overlaps; the more structured identifier wins, since an
# ORG inside an ADDRESS is part of that address.
PRIORITY = {t: i for i, t in enumerate(("RRN", "CARD", "PHONE", "EMAIL", "ADDRESS", "ORG", "PER"))}

LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

_HANGUL = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")
_UNIT = re.compile(r"[A-Za-z]+|\d+|\s+|[^\sA-Za-z\d]")


@dataclass(frozen=True)
class Span:
    """An entity occupying `[start, end)` of the NFC-normalised text."""

    start: int
    end: int
    label: str

    def text_from(self, text: str) -> str:
        return text[self.start : self.end]


def normalise(text: str) -> str:
    """Pin the normal form offsets are defined against.

    NFC composes Hangul into single code points and leaves compatibility
    characters like `㈜` alone. NFKC would expand them and silently invalidate
    every offset downstream.
    """
    return unicodedata.normalize("NFC", text)


def presplit(text: str) -> list[tuple[int, int]]:
    """Split into tagging units, returning `(start, end)` offsets only.

    Each Hangul syllable becomes its own unit so a span can end between a name
    and the particle glued to it. Latin words and digit runs stay whole — there
    is nothing to gain from shattering them and it lengthens the sequence.

    Returns offsets rather than substrings so nothing can drift: the caller
    always slices the original text.
    """
    units: list[tuple[int, int]] = []
    for match in _UNIT.finditer(text):
        chunk = match.group()
        if chunk.isspace():
            continue
        start = match.start()
        if _HANGUL.match(chunk):
            # Regex alternation already yields single non-Latin chars, but be
            # explicit: one unit per syllable.
            for offset, _ in enumerate(chunk):
                units.append((start + offset, start + offset + 1))
        else:
            units.append((start, match.end()))
    return units


def resolve_overlaps(spans: list[Span]) -> list[Span]:
    """Flatten overlapping spans: longest wins, then schema priority."""
    ordered = sorted(spans, key=lambda s: (-(s.end - s.start), PRIORITY.get(s.label, 99), s.start))
    kept: list[Span] = []
    for span in ordered:
        if any(span.start < k.end and k.start < span.end for k in kept):
            continue
        kept.append(span)
    return sorted(kept, key=lambda s: s.start)


def spans_to_bio(units: list[tuple[int, int]], spans: list[Span]) -> list[str]:
    """Label each unit, BIO, from character spans."""
    tags = ["O"] * len(units)
    for span in resolve_overlaps(spans):
        covered = [i for i, (s, e) in enumerate(units) if s >= span.start and e <= span.end]
        for position, index in enumerate(covered):
            tags[index] = f"{'B' if position == 0 else 'I'}-{span.label}"
    return tags


def bio_to_spans(units: list[tuple[int, int]], tags: list[str]) -> list[Span]:
    """Recover character spans from unit-level BIO tags."""
    spans: list[Span] = []
    start = end = None
    label = None
    for (unit_start, unit_end), tag in zip(units, tags):
        if tag.startswith("B-"):
            if label is not None:
                spans.append(Span(start, end, label))
            start, end, label = unit_start, unit_end, tag[2:]
        elif tag.startswith("I-") and label == tag[2:]:
            end = unit_end
        else:
            if label is not None:
                spans.append(Span(start, end, label))
            start = end = label = None
    if label is not None:
        spans.append(Span(start, end, label))
    return spans
