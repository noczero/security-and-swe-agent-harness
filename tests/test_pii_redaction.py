"""Redaction.

The whole risk here is offsets. A placeholder is almost never the same length as
the entity it replaces, so applying substitutions left-to-right invalidates every
later span the moment the first one lands. Right-to-left is not a style choice.

The second risk is normalisation: offsets are defined against NFC, so redacting
a non-NFC string must normalise first or the spans point at the wrong characters.
"""

from pii.encoding import redact
from pii.schema import Span, normalise


class TestOffsetsSurviveSubstitution:
    def test_a_single_span_is_replaced_by_its_type(self):
        assert redact("김철수는 학생입니다", [Span(0, 3, "PER")]) == "[PER]는 학생입니다"

    def test_multiple_spans_all_land_in_the_right_place(self):
        """Left-to-right would corrupt every span after the first."""
        text = "김철수 010-2345-6789 john@example.com"
        spans = [Span(0, 3, "PER"), Span(4, 17, "PHONE"), Span(18, 34, "EMAIL")]
        assert redact(text, spans) == "[PER] [PHONE] [EMAIL]"

    def test_order_of_the_span_list_does_not_matter(self):
        text = "김철수 010-2345-6789 john@example.com"
        spans = [Span(0, 3, "PER"), Span(4, 17, "PHONE"), Span(18, 34, "EMAIL")]
        assert redact(text, spans) == redact(text, list(reversed(spans)))

    def test_a_placeholder_longer_than_the_entity_does_not_shift_later_spans(self):
        """`[ADDRESS]` is 9 characters replacing 2 — the shift is real and forward."""
        text = "서울 김철수"
        assert redact(text, [Span(0, 2, "ADDRESS"), Span(3, 6, "PER")]) == "[ADDRESS] [PER]"

    def test_adjacent_spans_do_not_swallow_the_character_between_them(self):
        assert redact("김철수 이영희", [Span(0, 3, "PER"), Span(4, 7, "PER")]) == "[PER] [PER]"

    def test_a_span_at_the_very_end_is_replaced(self):
        assert redact("담당자는 김철수", [Span(5, 8, "PER")]) == "담당자는 [PER]"


class TestParticlesSurvive:
    def test_the_particle_glued_to_a_name_is_left_in_the_text(self):
        """The span excludes the particle, so redaction must not eat it."""
        assert redact("박지은은 회의를 준비했습니다", [Span(0, 3, "PER")]) == "[PER]은 회의를 준비했습니다"

    def test_a_name_whose_final_syllable_is_particle_shaped_keeps_both(self):
        redacted = redact("한지은은 학교에 갔습니다", [Span(0, 3, "PER")])
        assert redacted.startswith("[PER]은"), redacted


class TestNormalisation:
    def test_input_is_normalised_before_offsets_are_applied(self):
        """NFD 김철수 is 8 code points, so an NFC span of (0,3) would slice mid-name."""
        import unicodedata

        decomposed = unicodedata.normalize("NFD", "김철수는 학생입니다")
        assert len(decomposed) != len(normalise(decomposed))
        assert redact(decomposed, [Span(0, 3, "PER")]) == "[PER]는 학생입니다"

    def test_output_is_nfc(self):
        assert redact("김철수는", [Span(0, 3, "PER")]) == normalise(redact("김철수는", [Span(0, 3, "PER")]))


class TestDegenerate:
    def test_no_spans_returns_the_normalised_text_unchanged(self):
        assert redact("nothing to hide here", []) == "nothing to hide here"

    def test_the_whole_string_can_be_an_entity(self):
        assert redact("john@example.com", [Span(0, 16, "EMAIL")]) == "[EMAIL]"
