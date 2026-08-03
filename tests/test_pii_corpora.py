"""Public corpus ingestion.

Two properties matter more than throughput: spans must slice to their entity
exactly (a shifted offset is silently mislabelled training data), and the
held-out slice must be recorded rather than promised.

The span-extraction logic is tested on hand-built rows so it runs without a
network; the real corpora are exercised in one marked test.
"""

import pytest

from pii.corpora import (
    CORPORA,
    DROPPED,
    FEW_NERD_MAP,
    KLUE_MAP,
    REJECTED,
    _spans_from_char_bio,
    _spans_from_word_bio,
    quarantine,
    summarise,
)
from pii.schema import Span, bio_to_spans, presplit, spans_to_bio
from pii.synth import Example


class TestCharLevelExtraction:
    """KLUE-NER is one tag per character, so offsets are indices directly."""

    def test_single_entity(self):
        chars = list("김철수는 학생")
        tags = ["B-PER", "I-PER", "I-PER"] + ["O"] * 4
        text, spans = _spans_from_char_bio(chars, tags)
        assert text == "김철수는 학생"
        assert spans == [Span(0, 3, "PER")]
        assert text[spans[0].start : spans[0].end] == "김철수"

    def test_two_adjacent_entities_do_not_merge(self):
        chars = list("김철수박영희")
        tags = ["B-PER"] * 1 + ["I-PER"] * 2 + ["B-PER"] + ["I-PER"] * 2
        _, spans = _spans_from_char_bio(chars, tags)
        assert len(spans) == 2

    def test_entity_at_end_of_sequence_is_closed(self):
        chars = list("담당 김철수")
        tags = ["O"] * 3 + ["B-PER", "I-PER", "I-PER"]
        text, spans = _spans_from_char_bio(chars, tags)
        assert spans == [Span(3, 6, "PER")]
        assert text[3:6] == "김철수"

    def test_no_entities_yields_no_spans(self):
        _, spans = _spans_from_char_bio(list("아무것도"), ["O"] * 4)
        assert spans == []


class TestWordLevelExtraction:
    """Few-NERD is one coarse label per word, joined by single spaces."""

    def test_multiword_entity_spans_the_whole_name(self):
        words = ["Contact", "John", "Smith", "today"]
        labels = ["O", "person", "person", "O"]
        text, spans = _spans_from_word_bio(words, labels)
        assert text == "Contact John Smith today"
        assert len(spans) == 1
        assert text[spans[0].start : spans[0].end] == "John Smith"

    def test_consecutive_different_types_split(self):
        words = ["John", "Acme"]
        labels = ["person", "organization"]
        text, spans = _spans_from_word_bio(words, labels)
        assert [text[s.start : s.end] for s in spans] == ["John", "Acme"]
        assert [s.label for s in spans] == ["PER", "ORG"]

    def test_unmapped_labels_are_dropped_not_guessed(self):
        """location is a city, not a street address — mapping it would teach false positives."""
        words = ["He", "lives", "in", "Seoul"]
        labels = ["O", "O", "O", "location"]
        _, spans = _spans_from_word_bio(words, labels)
        assert spans == [], "location must not become ADDRESS"

    def test_entity_at_end_is_closed(self):
        words = ["Signed", "by", "Acme"]
        labels = ["O", "O", "organization"]
        text, spans = _spans_from_word_bio(words, labels)
        assert text[spans[0].start : spans[0].end] == "Acme"


class TestMappingIsDeliberatelyNarrow:
    def test_only_person_and_org_are_mapped(self):
        assert set(KLUE_MAP.values()) == {"PER", "ORG"}
        assert set(FEW_NERD_MAP.values()) == {"PER", "ORG"}

    def test_every_dropped_label_has_a_recorded_reason(self):
        assert DROPPED, "dropping labels silently would look like an oversight"
        for reason in DROPPED.values():
            assert len(reason) > 15

    def test_rejected_corpora_carry_their_reason(self):
        assert "CoNLL-2003" in REJECTED and "licence" in " ".join(REJECTED.values()).lower()

    def test_every_used_corpus_declares_a_licence(self):
        for info in CORPORA.values():
            assert info.licence and info.licence != "unknown"


class TestQuarantine:
    def test_train_and_holdout_are_disjoint_and_complete(self):
        examples = [Example(text=f"t{i}", spans=[], bucket="en") for i in range(100)]
        train, held, manifest = quarantine(examples, holdout=0.2, seed=0)
        assert len(train) == 80 and len(held) == 20
        assert not ({e.text for e in train} & {e.text for e in held})
        assert len(train) + len(held) == len(examples)

    def test_manifest_records_which_rows_were_held_out(self):
        """The exclusion has to be checkable, not merely asserted."""
        examples = [Example(text=f"t{i}", spans=[], bucket="en") for i in range(50)]
        _, held, manifest = quarantine(examples, holdout=0.2, seed=3)
        assert len(manifest["held_out_indices"]) == len(held)
        assert manifest["seed"] == 3
        assert manifest["n_total"] == 50

    def test_quarantine_is_deterministic(self):
        examples = [Example(text=f"t{i}", spans=[], bucket="en") for i in range(40)]
        assert quarantine(examples, seed=1)[2] == quarantine(examples, seed=1)[2]


class TestSummarise:
    def test_counts_per_bucket_and_type(self):
        examples = [
            Example("a", [Span(0, 1, "PER")], "en"),
            Example("b", [Span(0, 1, "PER"), Span(1, 2, "ORG")], "ko"),
        ]
        assert summarise(examples) == {"en": {"PER": 1}, "ko": {"PER": 1, "ORG": 1}}


@pytest.mark.slow
class TestRealCorpora:
    def test_klue_rows_round_trip(self):
        from pii.corpora import load_klue_ner

        rows = load_klue_ner(limit=300)
        assert rows, "KLUE-NER produced nothing"
        for example in rows[:100]:
            units = presplit(example.text)
            assert bio_to_spans(units, spans_to_bio(units, example.spans)) == example.spans

    def test_few_nerd_rows_round_trip(self):
        from pii.corpora import load_few_nerd

        rows = load_few_nerd(limit=300)
        assert rows, "Few-NERD produced nothing"
        for example in rows[:100]:
            units = presplit(example.text)
            assert bio_to_spans(units, spans_to_bio(units, example.spans)) == example.spans
