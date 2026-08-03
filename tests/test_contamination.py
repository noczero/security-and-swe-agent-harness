"""Contamination detection.

The risk being guarded against is a false accusation as much as a missed one:
over-flagging understates the genuine result, so the thresholds must not fire on
incidental resemblance.
"""

from swe_harness.contamination import (
    added_lines,
    classify,
    leaked_fraction,
    similarity,
    summarise,
)

GOLD = """diff --git a/django/forms/fields.py b/django/forms/fields.py
--- a/django/forms/fields.py
+++ b/django/forms/fields.py
@@ -199,6 +199,7 @@
         result.validators = self.validators[:]
+        result.error_messages = copy.deepcopy(self.error_messages, memo)
         return result
"""


class TestAddedLines:
    def test_ignores_diff_headers_and_trivial_lines(self):
        lines = added_lines(GOLD)
        assert lines == ["result.error_messages = copy.deepcopy(self.error_messages, memo)"]

    def test_ignores_comments(self):
        assert added_lines("+# this is a explanatory comment line\n") == []


class TestLeakedFraction:
    def test_detects_verbatim_reproduction_of_the_fix(self):
        response = "The fix is:\n    result.error_messages = copy.deepcopy(self.error_messages, memo)\n"
        assert leaked_fraction(response, GOLD) == 1.0

    def test_indifferent_to_whitespace(self):
        response = "result.error_messages   =    copy.deepcopy(self.error_messages,  memo)"
        assert leaked_fraction(response, GOLD) == 1.0

    def test_unrelated_answer_scores_zero(self):
        assert leaked_fraction("I would need to inspect the repository first.", GOLD) == 0.0

    def test_empty_gold_patch_is_not_a_leak(self):
        assert leaked_fraction("anything at all", "") == 0.0


class TestClassify:
    def test_verbatim_fix_is_flagged(self):
        assert classify(leak=1.0, sim=0.95) == "likely-memorised"

    def test_partial_recall_is_suspicious_not_condemned(self):
        assert classify(leak=0.5, sim=0.3) == "suspicious"

    def test_incidental_resemblance_stays_clean(self):
        """Guards the false-positive direction: over-flagging understates the result."""
        assert classify(leak=0.1, sim=0.4) == "clean"


class TestSimilarity:
    def test_identical_patches_score_one(self):
        assert similarity(GOLD, GOLD) == 1.0

    def test_empty_patch_scores_zero(self):
        assert similarity("", GOLD) == 0.0


class TestSummarise:
    def test_reports_flagged_separately_from_the_rest(self):
        probes = [
            {"instance_id": "a", "verdict": "clean"},
            {"instance_id": "b", "verdict": "likely-memorised"},
            {"instance_id": "c", "verdict": "clean"},
        ]
        result = summarise(probes)

        assert result["flagged"] == 1
        assert result["flagged_ids"] == ["b"]
        assert "remaining 2" in result["conclusion"]


class TestProbeSimilarity:
    """Regression: a prose probe answer has no '+' lines, so comparing only
    added_lines() scored every probe 0.0 and made half of classify() dead."""

    def test_prose_answer_reproducing_the_fix_scores_high(self):
        response = "You should add:\n    result.error_messages = copy.deepcopy(self.error_messages, memo)\n"
        assert similarity(response, GOLD) > 0.5

    def test_unrelated_prose_still_scores_low(self):
        response = "I cannot determine the fix without reading the repository source."
        assert similarity(response, GOLD) < 0.5


class TestProposedText:
    """A model quoting a line as code it intends to REMOVE has not reproduced it.

    Regression: the original detector searched the whole response, so a diff whose
    `-` side happened to contain the gold line scored leak=1.0 and flagged the
    one instance the harness gained.
    """

    def test_removed_lines_do_not_count_as_reproduction(self):
        response = (
            "```diff\n"
            "-        result.error_messages = self.error_messages.copy()\n"
            "+        result.error_messages = something_else(self)\n"
            "```\n"
        )
        assert leaked_fraction(response, GOLD_SINGLE) == 0.0

    def test_added_lines_still_count(self):
        response = "+        result.error_messages = self.error_messages.copy()\n"
        assert leaked_fraction(response, GOLD_SINGLE) == 1.0

    def test_plain_prose_proposal_still_counts(self):
        response = "You should write result.error_messages = self.error_messages.copy() there."
        assert leaked_fraction(response, GOLD_SINGLE) == 1.0

    def test_diff_headers_are_not_mistaken_for_removals(self):
        response = "--- a/x.py\n+++ b/x.py\n+        result.error_messages = self.error_messages.copy()\n"
        assert leaked_fraction(response, GOLD_SINGLE) == 1.0


GOLD_SINGLE = """diff --git a/django/forms/fields.py b/django/forms/fields.py
+        result.error_messages = self.error_messages.copy()
"""
