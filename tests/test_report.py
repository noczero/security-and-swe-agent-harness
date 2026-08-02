"""The lift table.

A lift number can hide a regression, so the comparison must surface per-instance
movement in both directions rather than only the net.
"""

import json

from swe_harness.report import MISSING, RESOLVED, UNRESOLVED, build_comparison, load_outcomes, render_markdown

IDS = ["a", "b", "c", "d"]


class TestLoadOutcomes:
    def test_reads_resolved_and_unresolved(self, tmp_path):
        report = tmp_path / "r.json"
        report.write_text(json.dumps({"resolved_ids": ["a"], "unresolved_ids": ["b"]}))

        outcomes = load_outcomes(report, ["a", "b"])
        assert outcomes == {"a": RESOLVED, "b": UNRESOLVED}

    def test_instance_absent_from_the_report_is_marked_not_run(self, tmp_path):
        """A task that could not be run must be visible, never silently a zero."""
        report = tmp_path / "r.json"
        report.write_text(json.dumps({"resolved_ids": ["a"]}))

        assert load_outcomes(report, ["a", "z"])["z"] == MISSING


class TestComparison:
    def test_counts_lift_as_the_difference(self):
        baseline = {"a": RESOLVED, "b": UNRESOLVED, "c": UNRESOLVED, "d": UNRESOLVED}
        harness = {"a": RESOLVED, "b": RESOLVED, "c": RESOLVED, "d": UNRESOLVED}

        result = build_comparison(baseline, harness, IDS)
        assert result["baseline_resolved"] == 1
        assert result["harness_resolved"] == 3
        assert result["lift"] == 2
        assert result["gained"] == ["b", "c"]

    def test_surfaces_regressions_rather_than_netting_them_out(self):
        baseline = {"a": RESOLVED, "b": UNRESOLVED, "c": UNRESOLVED, "d": UNRESOLVED}
        harness = {"a": UNRESOLVED, "b": RESOLVED, "c": RESOLVED, "d": UNRESOLVED}

        result = build_comparison(baseline, harness, IDS)
        assert result["lift"] == 1
        assert result["regressed"] == ["a"], "a net +1 hiding a regression must still show it"

    def test_flags_instances_not_run(self):
        baseline = {"a": RESOLVED, "b": MISSING, "c": UNRESOLVED, "d": UNRESOLVED}
        harness = {"a": RESOLVED, "b": UNRESOLVED, "c": UNRESOLVED, "d": UNRESOLVED}

        assert build_comparison(baseline, harness, IDS)["not_run"] == ["b"]


class TestRenderMarkdown:
    def test_states_both_totals_and_the_lift(self):
        baseline = {"a": UNRESOLVED, "b": UNRESOLVED, "c": UNRESOLVED, "d": UNRESOLVED}
        harness = {"a": RESOLVED, "b": UNRESOLVED, "c": UNRESOLVED, "d": UNRESOLVED}

        text = render_markdown(build_comparison(baseline, harness, IDS))
        assert "0/4" in text and "1/4" in text
        assert "Lift: +1" in text

    def test_reports_a_negative_lift_plainly(self):
        baseline = {"a": RESOLVED, "b": RESOLVED, "c": UNRESOLVED, "d": UNRESOLVED}
        harness = {"a": RESOLVED, "b": UNRESOLVED, "c": UNRESOLVED, "d": UNRESOLVED}

        text = render_markdown(build_comparison(baseline, harness, IDS))
        assert "Lift: -1" in text, "a harness that loses ground must say so"
