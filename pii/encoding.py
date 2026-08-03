"""Bridge between character spans and model tensors.

Everything here exists to keep character offsets exact across tokenization.
Units are fed to the tokenizer as pre-split words, so we never rely on
`return_offsets_mapping` — which the research showed drifts on NFD input and
includes the Metaspace leading space, a bug that scored a *correct* model 0/6.

The first subword of each unit carries that unit's label; the rest are masked
out of the loss with -100.
"""

from __future__ import annotations

from pii.schema import LABEL_TO_ID, LABELS, Span, bio_to_spans, normalise, presplit, spans_to_bio

IGNORE_INDEX = -100


def encode(text: str, spans: list[Span], tokenizer, max_length: int = 256) -> dict:
    """Text + character spans → model inputs with unit-aligned labels."""
    text = normalise(text)
    units = presplit(text)
    words = [text[s:e] for s, e in units]
    tags = spans_to_bio(units, spans)

    encoded = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )

    labels: list[int] = []
    previous = None
    for word_index in encoded.word_ids():
        if word_index is None:
            labels.append(IGNORE_INDEX)
        elif word_index != previous:
            labels.append(LABEL_TO_ID[tags[word_index]])
        else:
            labels.append(IGNORE_INDEX)  # only the first subword is supervised
        previous = word_index

    encoded["labels"] = labels
    return dict(encoded)


def decode(text: str, word_ids: list[int | None], predictions: list[int]) -> list[Span]:
    """Model predictions → character spans over the original text.

    Reads the label off each unit's *first* subword, which is the position the
    loss supervised, then rebuilds spans from unit offsets rather than from
    tokenizer offsets.
    """
    text = normalise(text)
    units = presplit(text)
    tags = ["O"] * len(units)

    seen: set[int] = set()
    for word_index, prediction in zip(word_ids, predictions):
        if word_index is None or word_index in seen or word_index >= len(units):
            continue
        seen.add(word_index)
        tags[word_index] = LABELS[prediction]

    return bio_to_spans(units, tags)


def redact(text: str, spans: list[Span]) -> str:
    """Replace spans with type placeholders, right-to-left so offsets stay valid."""
    text = normalise(text)
    for span in sorted(spans, key=lambda s: s.start, reverse=True):
        text = text[: span.start] + f"[{span.label}]" + text[span.end :]
    return text
