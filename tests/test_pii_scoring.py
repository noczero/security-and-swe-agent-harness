"""The character-span scorer.

This is the instrument every later claim is made with, so its failure modes
matter more than its happy path. In particular it must be *strict*: an
off-by-one is a miss, because that is the rule the hidden evaluation applies.
"""

import pytest

from pii.schema import Span
from pii.scoring import LOW_CONFIDENCE_SUPPORT, Example, as_dict, render, render_comparison, score


def ex(gold, predicted, bucket="en"):
    return Example(gold=gold, predicted=predicted, bucket=bucket)


class TestExactMatching:
    def test_a_perfect_prediction_scores_one(self):
        span = Span(0, 3, "PER")
        report = score([ex([span], [span])])
        assert report.micro_f1 == 1.0

    def test_off_by_one_end_is_a_miss(self):
        """The rule that disqualified an off-the-shelf model: 김민수는 vs 김민수."""
        report = score([ex([Span(0, 3, "PER")], [Span(0, 4, "PER")])])
        assert report.overall.hits == 0
        assert report.overall.precision == 0.0
        assert report.overall.recall == 0.0

    def test_off_by_one_start_is_a_miss(self):
        report = score([ex([Span(2, 5, "PER")], [Span(1, 5, "PER")])])
        assert report.overall.hits == 0

    def test_right_span_wrong_type_is_a_miss(self):
        report = score([ex([Span(0, 3, "PER")], [Span(0, 3, "ORG")])])
        assert report.overall.hits == 0
        assert report.by_type["PER"].recall == 0.0
        assert report.by_type["ORG"].precision == 0.0

    def test_a_label_outside_the_schema_cannot_score(self):
        report = score([ex([Span(0, 3, "PER")], [Span(0, 3, "PASSPORT")])])
        assert report.overall.hits == 0


class TestRepeatedEntities:
    def test_finding_one_of_two_occurrences_is_half_recall(self):
        gold = [Span(0, 3, "PER"), Span(10, 13, "PER")]
        report = score([ex(gold, [Span(0, 3, "PER")])])
        assert report.overall.recall == 0.5
        assert report.overall.precision == 1.0

    def test_predicting_the_same_span_twice_does_not_double_count(self):
        """Duplicate predictions must cost precision, not inflate recall."""
        report = score([ex([Span(0, 3, "PER")], [Span(0, 3, "PER"), Span(0, 3, "PER")])])
        assert report.overall.hits == 1
        assert report.overall.recall == 1.0
        assert report.overall.precision == 0.5


class TestPerTypeReporting:
    def test_types_are_never_blended(self):
        report = score([
            ex([Span(0, 3, "PER"), Span(5, 18, "PHONE")], [Span(0, 3, "PER")]),
        ])
        assert report.by_type["PER"].f1 == 1.0
        assert report.by_type["PHONE"].recall == 0.0
        assert report.by_type["PHONE"].f1 == 0.0

    def test_support_is_reported_for_every_type(self):
        report = score([ex([Span(0, 3, "PER")], [Span(0, 3, "PER")])])
        assert report.by_type["PER"].gold == 1
        assert report.by_type["CARD"].gold == 0

    def test_thin_types_are_flagged_low_confidence(self):
        report = score([ex([Span(0, 3, "PER")], [Span(0, 3, "PER")])])
        assert report.by_type["PER"].low_confidence, "1 instance must not read as a reliable 100%"

    def test_ample_support_is_not_flagged(self):
        many = [ex([Span(i, i + 3, "PER")], [Span(i, i + 3, "PER")]) for i in range(0, LOW_CONFIDENCE_SUPPORT * 4, 4)]
        report = score(many)
        assert not report.by_type["PER"].low_confidence

    def test_macro_f1_exposes_a_type_the_model_never_finds(self):
        """Micro would be dominated by the common type; macro must not be."""
        examples = [ex([Span(0, 3, "PER")], [Span(0, 3, "PER")]) for _ in range(20)]
        examples.append(ex([Span(0, 16, "CARD")], []))
        report = score(examples)
        assert report.micro_f1 > 0.9
        assert report.macro_f1 < 0.6, "macro must reflect the type scoring zero"


class TestLanguageBuckets:
    def test_buckets_are_reported_separately(self):
        report = score([
            ex([Span(0, 3, "PER")], [Span(0, 3, "PER")], bucket="en"),
            ex([Span(0, 3, "PER")], [], bucket="ko"),
        ])
        assert report.by_bucket["en"].f1 == 1.0
        assert report.by_bucket["ko"].recall == 0.0

    def test_a_sentence_counts_in_exactly_one_bucket(self):
        """Double-counting would inflate whichever language the model prefers."""
        report = score([ex([Span(0, 3, "PER")], [Span(0, 3, "PER")], bucket="code_switched")])
        assert report.by_bucket["code_switched"].gold == 1
        assert report.by_bucket["en"].gold == 0
        assert report.by_bucket["ko"].gold == 0
        assert report.overall.gold == 1

    def test_an_unknown_bucket_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="bucket"):
            Example(gold=[], predicted=[], bucket="japanese")


class TestDegenerateInputs:
    def test_no_predictions_at_all(self):
        report = score([ex([Span(0, 3, "PER")], [])])
        assert report.overall.precision == 0.0
        assert report.overall.recall == 0.0
        assert report.micro_f1 == 0.0

    def test_predictions_with_no_gold(self):
        report = score([ex([], [Span(0, 3, "PER")])])
        assert report.overall.precision == 0.0
        assert report.overall.recall == 0.0

    def test_empty_everything_does_not_divide_by_zero(self):
        report = score([ex([], [])])
        assert report.micro_f1 == 0.0
        assert report.macro_f1 == 0.0

    def test_no_examples_at_all(self):
        report = score([])
        assert report.micro_f1 == 0.0


class TestRelaxedMatching:
    """`match="overlap"` exists so the off-the-shelf baseline is not a strawman.

    That model can only emit word-level spans, so exact-only scoring measures an
    architectural limit rather than model quality. The gap between the two modes
    is the evidence, so both get reported.
    """

    def test_the_particle_overrun_that_misses_exactly_hits_under_overlap(self):
        example = ex([Span(0, 3, "PER")], [Span(0, 4, "PER")])
        assert score([example]).overall.hits == 0
        assert score([example], match="overlap").overall.hits == 1

    def test_overlap_still_requires_the_right_type(self):
        example = ex([Span(0, 3, "PER")], [Span(0, 4, "ORG")])
        assert score([example], match="overlap").overall.hits == 0

    def test_disjoint_spans_do_not_overlap(self):
        example = ex([Span(0, 3, "PER")], [Span(5, 9, "PER")])
        assert score([example], match="overlap").overall.hits == 0

    def test_touching_spans_do_not_overlap(self):
        """`[0,3)` and `[3,6)` share no character, so they must not match."""
        example = ex([Span(0, 3, "PER")], [Span(3, 6, "PER")])
        assert score([example], match="overlap").overall.hits == 0

    def test_matching_is_one_to_one_so_spraying_predictions_costs_precision(self):
        example = ex([Span(0, 10, "PER")], [Span(0, 4, "PER"), Span(5, 9, "PER")])
        report = score([example], match="overlap")
        assert report.overall.hits == 1
        assert report.overall.recall == 1.0
        assert report.overall.precision == 0.5

    def test_an_unknown_mode_is_rejected_rather_than_silently_exact(self):
        with pytest.raises(ValueError, match="match must be"):
            score([ex([], [])], match="fuzzy")


class TestRender:
    def test_table_shows_support_and_flags_thin_rows(self):
        text = render(score([ex([Span(0, 3, "PER")], [Span(0, 3, "PER")])]), title="t")
        assert "micro-F1" in text and "macro-F1" in text
        assert "PER" in text
        assert "⚠︎" in text, "a 1-instance row must carry its caveat"

    def test_comparison_puts_every_set_in_one_table(self):
        """The DEV-to-GEN gap has to be visible without cross-referencing."""
        good = score([ex([Span(0, 3, "PER")], [Span(0, 3, "PER")])])
        bad = score([ex([Span(0, 3, "PER")], [])])
        text = render_comparison({"dev": good, "gen": bad})
        assert "dev" in text and "gen" in text
        assert "1.0000" in text and "0.0000" in text

    def test_as_dict_is_json_serialisable_and_keeps_support(self):
        import json

        payload = as_dict(score([ex([Span(0, 3, "PER")], [Span(0, 3, "PER")])]))
        assert json.loads(json.dumps(payload))["by_type"]["PER"]["support"] == 1
        assert "CARD" not in payload["by_type"], "types with no data must not pad the report"
