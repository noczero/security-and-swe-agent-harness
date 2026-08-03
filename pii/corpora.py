"""Public corpora, mapped onto our label set and quarantined.

Two things this module exists to get right, beyond loading data:

**Honest label mapping.** These are general NER corpora, not PII corpora. Only
person and organisation transfer cleanly. `LC` in KLUE and `location` in Few-NERD
are cities and countries, not street addresses, so they are *dropped* rather than
mapped onto `ADDRESS` — mapping them would train the model to call "서울" an
address and then score it as a false positive against the real definition.

**Auditable quarantine.** Held-out slices are recorded by index so the exclusion
can be checked rather than believed. The corpora research flagged that a hidden
Korean PII benchmark plausibly draws on the same public sources, so which rows
were trained on has to be a fact on disk.

Licences are carried alongside the data so the data card can state them without
anyone re-deriving them later.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from pii.schema import Span, normalise
from pii.synth import Example

# Only PER and ORG survive the mapping; everything else is dropped deliberately.
KLUE_MAP = {"PS": "PER", "OG": "ORG"}
FEW_NERD_MAP = {"person": "PER", "organization": "ORG"}

# Dropped, and why — recorded so the choice is visible in the data card.
DROPPED = {
    "KLUE:LC": "city/country, not a street address; mapping it would teach false positives",
    "KLUE:DT": "dates are not a scored entity type",
    "KLUE:TI": "times are not a scored entity type",
    "KLUE:QT": "quantities are not a scored entity type",
    "few-nerd:location": "city/country, not a street address",
    "few-nerd:building": "not a scored entity type",
    "few-nerd:art/event/product/other": "not scored entity types",
}


@dataclass(frozen=True)
class CorpusInfo:
    name: str
    licence: str
    language: str
    url: str
    note: str = ""


CORPORA = {
    "klue-ner": CorpusInfo(
        name="KLUE-NER",
        licence="CC-BY-SA-4.0",
        language="ko",
        url="https://huggingface.co/datasets/klue/klue",
        note="Character-level BIO. PS and OG mapped; LC/DT/TI/QT dropped.",
    ),
    "few-nerd": CorpusInfo(
        name="Few-NERD (supervised)",
        licence="CC-BY-SA-4.0",
        language="en",
        url="https://huggingface.co/datasets/DFKI-SLT/few-nerd",
        note="Word-level. person and organization mapped; the rest dropped.",
    ),
}

# Considered and deliberately not used. Recorded because an absence with a reason
# is evidence of diligence, whereas a silent absence looks like an oversight.
REJECTED = {
    "CoNLL-2003": "Reuters copyright; not licensed for redistribution or training here",
    "OntoNotes 5": "LDC licence, non-commercial and not freely redistributable",
    "ai4privacy (all sizes)": "custom restrictive licence; data is watermarked",
    "MultiNERD": "NonCommercial licence",
    "WikiANN": "licence recorded as unknown — not something to put in a data card",
    "AI-Hub Korean sets": "territorial restriction on export out of Korea",
    "KMOU / NAVER 2018": "NonCommercial and competition-only terms respectively",
}


def _spans_from_char_bio(chars: list[str], tags: list[str]) -> tuple[str, list[Span]]:
    """KLUE-style: one tag per character. Offsets are the character indices."""
    text = "".join(chars)
    spans: list[Span] = []
    start = None
    label = None
    for index, tag in enumerate(tags + ["O"]):
        if tag.startswith("B-"):
            if label:
                spans.append(Span(start, index, label))
            start, label = index, tag[2:]
        elif tag.startswith("I-") and label == tag[2:]:
            continue
        else:
            if label:
                spans.append(Span(start, index, label))
            start = label = None
    return text, spans


def _spans_from_word_bio(words: list[str], labels: list[str]) -> tuple[str, list[Span]]:
    """Few-NERD-style: one coarse label per word, joined by single spaces."""
    text_parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for word in words:
        if text_parts:
            cursor += 1
        offsets.append((cursor, cursor + len(word)))
        cursor += len(word)
        text_parts.append(word)
    text = " ".join(text_parts)

    spans: list[Span] = []
    start = None
    label = None
    for index, raw in enumerate(labels + ["O"]):
        mapped = FEW_NERD_MAP.get(raw)
        if mapped and mapped == label:
            continue
        if label:
            spans.append(Span(offsets[start][0], offsets[index - 1][1], label))
            start = label = None
        if mapped:
            start, label = index, mapped
    return text, spans


def _keep(text: str, spans: list[Span]) -> Example | None:
    """Normalise and reject anything whose spans do not slice cleanly.

    A corpus row that fails this is dropped rather than repaired: silently
    shifted offsets are worse than a slightly smaller dataset.
    """
    text = normalise(text)
    kept = [s for s in spans if 0 <= s.start < s.end <= len(text) and text[s.start : s.end].strip()]
    if not kept:
        return None
    return Example(text=text, spans=kept, bucket="ko" if any("가" <= c <= "힣" for c in text) else "en")


def load_klue_ner(limit: int | None = None, split: str = "train") -> list[Example]:
    from datasets import load_dataset

    names = None
    rows = load_dataset("klue/klue", "ner", split=f"{split}[:{limit}]" if limit else split)
    names = rows.features["ner_tags"].feature.names
    out: list[Example] = []
    for row in rows:
        tags = [names[t] for t in row["ner_tags"]]
        tags = [f"{t[:2]}{KLUE_MAP[t[2:]]}" if t[2:] in KLUE_MAP else "O" for t in tags]
        text, spans = _spans_from_char_bio(row["tokens"], tags)
        example = _keep(text, spans)
        if example:
            out.append(example)
    return out


def load_few_nerd(limit: int | None = None, split: str = "train") -> list[Example]:
    from datasets import load_dataset

    rows = load_dataset("DFKI-SLT/few-nerd", "supervised", split=f"{split}[:{limit}]" if limit else split)
    names = rows.features["ner_tags"].feature.names
    out: list[Example] = []
    for row in rows:
        labels = [names[t] for t in row["ner_tags"]]
        text, spans = _spans_from_word_bio(row["tokens"], labels)
        example = _keep(text, spans)
        if example:
            out.append(example)
    return out


def quarantine(examples: list[Example], holdout: float = 0.2, seed: int = 0) -> tuple[list[Example], list[Example], dict]:
    """Split into train and a held-out slice, recording which rows were held out.

    The manifest is the point: it makes "we did not train on the evaluation
    rows" checkable rather than asserted.
    """
    import random

    indices = list(range(len(examples)))
    random.Random(seed).shuffle(indices)
    cut = int(len(indices) * holdout)
    held_indices = sorted(indices[:cut])
    train_indices = sorted(indices[cut:])
    manifest = {"seed": seed, "holdout_fraction": holdout, "held_out_indices": held_indices,
                "n_total": len(examples), "n_train": len(train_indices), "n_held_out": len(held_indices)}
    return ([examples[i] for i in train_indices], [examples[i] for i in held_indices], manifest)


def write_manifest(path: Path, manifests: dict[str, dict]) -> None:
    payload = {
        "corpora": {k: asdict(v) for k, v in CORPORA.items()},
        "rejected": REJECTED,
        "dropped_labels": DROPPED,
        "quarantine": manifests,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def summarise(examples: list[Example]) -> dict[str, dict[str, int]]:
    """Counts per bucket and entity type, for the data card's balance claim."""
    out: dict[str, dict[str, int]] = {}
    for example in examples:
        bucket = out.setdefault(example.bucket, {})
        for span in example.spans:
            bucket[span.label] = bucket.get(span.label, 0) + 1
    return out
