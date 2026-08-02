"""Failure-mode analysis.

This is evidence for the design doc, so it has to count what it claims to count —
an inflated "never submitted" figure would overstate the case for the harness.
"""

import json

from swe_harness.failure_modes import commands_of, render_markdown, summarise_instance, summarise_run


def trajectory(instance_id, commands, *, exit_status="LimitsExceeded", submission=""):
    return {
        "instance_id": instance_id,
        "info": {"exit_status": exit_status, "submission": submission},
        "messages": [
            {"tool_calls": [{"function": {"arguments": json.dumps({"command": c})}}]} for c in commands
        ],
    }


class TestCommandsOf:
    def test_extracts_commands_in_order(self):
        assert commands_of(trajectory("x", ["ls", "cat a"])) == ["ls", "cat a"]

    def test_survives_malformed_tool_call_arguments(self):
        traj = {"messages": [{"tool_calls": [{"function": {"arguments": "not json"}}]}]}
        assert commands_of(traj) == []


class TestSummariseInstance:
    def test_counts_repeats_ignoring_whitespace(self):
        row = summarise_instance(trajectory("x", ["ls -la", "ls    -la", "ls -la"]))
        assert row["commands"] == 3
        assert row["distinct"] == 1
        assert row["max_repeat"] == 3

    def test_submitted_reflects_a_real_submission(self):
        assert summarise_instance(trajectory("x", ["ls"], submission="diff --git ..."))["submitted"]
        assert not summarise_instance(trajectory("x", ["ls"]))["submitted"]

    def test_detects_whether_git_diff_was_ever_run(self):
        assert summarise_instance(trajectory("x", ["git diff"]))["ran_git_diff"]
        assert not summarise_instance(trajectory("x", ["ls"]))["ran_git_diff"]


class TestSummariseRun:
    def test_aggregates_across_instances(self, tmp_path):
        for name, cmds, sub in [
            ("a", ["x", "x", "x", "y"], ""),
            ("b", ["p", "q", "r"], "diff"),
        ]:
            d = tmp_path / name
            d.mkdir()
            (d / f"{name}.traj.json").write_text(json.dumps(trajectory(name, cmds, submission=sub)))

        summary = summarise_run(tmp_path)
        assert summary["instances"] == 2
        assert summary["looped"] == ["a"], "only the instance repeating 3+ times counts"
        assert summary["never_submitted"] == ["a"]
        assert summary["redundant_commands"] == 2
        assert summary["redundant_pct"] == 29  # 2 of 7

    def test_empty_run_does_not_divide_by_zero(self, tmp_path):
        assert summarise_run(tmp_path)["instances"] == 0


class TestRenderMarkdown:
    def test_reports_the_counts_it_claims(self, tmp_path):
        d = tmp_path / "a"
        d.mkdir()
        (d / "a.traj.json").write_text(json.dumps(trajectory("a", ["x", "x", "x"])))

        text = render_markdown(summarise_run(tmp_path), "baseline")
        assert "**1/1**" in text
        assert "`a`" in text
