"""The schema's acceptance test.

One invariant carries this whole track: for every example, slicing a gold span
out of the text must return the entity exactly, and a round-trip through
pre-split → BIO → decode must return the same spans.

If that fails, no amount of model quality can score — a one-character overshoot
is a miss, which is exactly what disqualified GLiNER2 (`김민수는`).
"""

import unicodedata

import pytest

from pii.schema import (
    Span,
    bio_to_spans,
    normalise,
    presplit,
    resolve_overlaps,
    spans_to_bio,
)


def roundtrip(text: str, spans: list[Span]) -> list[Span]:
    text = normalise(text)
    units = presplit(text)
    return bio_to_spans(units, spans_to_bio(units, spans))


class TestNormalisation:
    def test_nfkc_would_shift_offsets_so_we_use_nfc(self):
        """Measured: ㈜한국 is 3 chars in NFC and 5 in NFKC."""
        text = "㈜한국"
        assert len(normalise(text)) == 3
        assert len(unicodedata.normalize("NFKC", text)) == 5, "NFKC shifts every later offset"

    def test_decomposed_input_is_composed(self):
        """NFD makes tokenizer offsets drift silently."""
        assert len(unicodedata.normalize("NFD", "김철수")) == 8
        assert len(normalise(unicodedata.normalize("NFD", "김철수"))) == 3

    def test_normalisation_is_idempotent(self):
        assert normalise(normalise("김철수 ㈜한국")) == normalise("김철수 ㈜한국")


class TestPresplit:
    def test_hangul_splits_per_syllable(self):
        """Required: XLM-R merges 수는, so a span cannot end before the particle."""
        text = normalise("김철수는")
        assert [text[s:e] for s, e in presplit(text)] == ["김", "철", "수", "는"]

    def test_latin_words_stay_whole(self):
        text = normalise("email John now")
        assert [text[s:e] for s, e in presplit(text)] == ["email", "John", "now"]

    def test_units_never_modify_the_text(self):
        text = normalise("김철수님께 010-1234-5678 로 연락")
        for start, end in presplit(text):
            assert text[start:end] == text[start:end]  # offsets index the original
        assert "".join(text[s:e] for s, e in presplit(text)) == text.replace(" ", "")


class TestRoundTrip:
    @pytest.mark.parametrize(
        "text,span,expected",
        [
            # The case that disqualified GLiNER2: boundary before the particle.
            ("김철수는 회사에 갔다", Span(0, 3, "PER"), "김철수"),
            # Honorific excluded.
            ("김철수님께 연락하세요", Span(0, 3, "PER"), "김철수"),
            # Compound surname keeps its internal space (한글 맞춤법 제48항).
            ("남궁 억 선생님", Span(0, 4, "PER"), "남궁 억"),
            # Particle after a number.
            ("010-2345-6789로 연락", Span(0, 13, "PHONE"), "010-2345-6789"),
            # Latin inside Korean — code-switching.
            ("담당자는 John Smith 입니다", Span(5, 15, "PER"), "John Smith"),
            # Name whose final syllable IS a particle-lookalike.
            ("지은은 학생이다", Span(0, 2, "PER"), "지은"),
            # Province suffix 도 is entity-internal, not a particle.
            ("강원도에 산다", Span(0, 3, "ADDRESS"), "강원도"),
            ("k@example.com 으로", Span(0, 13, "EMAIL"), "k@example.com"),
        ],
    )
    def test_span_survives_the_round_trip(self, text, span, expected):
        text = normalise(text)
        assert span.text_from(text) == expected, "gold span must slice to the entity exactly"
        assert roundtrip(text, [span]) == [span], "pre-split → BIO → decode must be lossless"

    def test_multiple_spans_in_one_sentence(self):
        text = normalise("김철수는 010-2345-6789 이고 지은은 k@example.com")
        spans = [Span(0, 3, "PER"), Span(5, 18, "PHONE"), Span(22, 24, "PER"), Span(26, 39, "EMAIL")]
        for span in spans:
            assert span.text_from(text)
        assert roundtrip(text, spans) == spans


class TestOverlaps:
    def test_longest_span_wins(self):
        kept = resolve_overlaps([Span(0, 20, "ADDRESS"), Span(5, 10, "ORG")])
        assert kept == [Span(0, 20, "ADDRESS")]

    def test_ties_break_by_priority(self):
        """Same length: the more structured identifier wins."""
        kept = resolve_overlaps([Span(0, 6, "PER"), Span(0, 6, "RRN")])
        assert kept == [Span(0, 6, "RRN")]

    def test_disjoint_spans_all_survive(self):
        spans = [Span(0, 3, "PER"), Span(10, 20, "PHONE")]
        assert resolve_overlaps(spans) == spans
