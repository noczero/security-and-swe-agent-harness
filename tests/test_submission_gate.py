"""Verifier-gated submission.

Replays the third defect from the captured baseline: the agent applied a fix,
then never ran `git diff` and never submitted, so the work was discarded and the
instance scored unresolved.
"""

from swe_harness.agent import SYNTAX_PROBE_MARKER
from swe_harness.testing import SUBMIT_MARKER, assistant, output, probe_output
from tests.test_agent import run

REAL_DIFF = "diff --git a/django/forms/fields.py b/django/forms/fields.py\n+    result.error_messages = {}\n"


def _submits(diff: str = REAL_DIFF, syntax: str = ""):
    """Environment where a patch exists and the submit marker ends the run."""
    return [
        (SYNTAX_PROBE_MARKER, probe_output(syntax)),
        (SUBMIT_MARKER, output(f"{SUBMIT_MARKER}\n{diff}")),
        ("git diff", output(diff)),
    ]


class TestSubmissionGate:
    def test_submits_work_the_agent_would_have_abandoned(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("echo still thinking")],  # never submits on its own
            responses=_submits(),
            step_limit=4,
        )
        result = run(agent)

        assert result["exit_status"] == "Submitted", "a non-empty patch must not be abandoned"
        assert "fields.py" in result["submission"]

    def test_does_not_submit_an_empty_patch(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("echo did nothing")],
            responses=_submits(diff=""),
            step_limit=4,
        )
        result = run(agent)

        assert result["exit_status"] != "Submitted", "an empty patch cannot resolve anything"
        assert not result.get("submission")

    def test_warns_the_agent_when_it_has_produced_no_changes(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("echo did nothing")],
            responses=_submits(diff=""),
            step_limit=4,
        )
        run(agent)

        text = " ".join(str(m.get("content", "")) for m in agent.messages).lower()
        assert "no changes" in text, "the agent should learn it has nothing to submit while it still has budget"

    def test_refuses_to_submit_a_patch_that_does_not_parse(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("echo done")],
            responses=_submits(syntax="django/forms/fields.py:203: unindent does not match"),
            step_limit=4,
        )
        result = run(agent)

        assert result["exit_status"] != "Submitted", "a syntactically broken patch must not be submitted"
        text = " ".join(str(m.get("content", "")) for m in agent.messages).lower()
        assert "does not parse" in text

    def test_the_agents_own_submission_is_left_alone(self, build_agent):
        agent, _, _ = build_agent(
            [assistant(f"echo {SUBMIT_MARKER} && cat patch.txt")],
            responses=_submits(),
            step_limit=8,
        )
        result = run(agent)

        assert result["exit_status"] == "Submitted"
        # Submitted on its own first step, long before the gate could fire.
        assert agent.n_calls == 1

    def test_gate_consumes_no_llm_budget(self, build_agent):
        agent, model, _ = build_agent(
            [assistant("echo still thinking")],
            responses=_submits(),
            step_limit=4,
        )
        run(agent)

        # The gate fires at step_limit - reserve, so the run ends before the
        # budget is spent — and never spends more than it.
        assert agent.n_calls <= 4
        assert len(model.queries) == agent.n_calls

    def test_no_changes_warning_is_not_repeated_every_step(self, build_agent):
        """The gate re-arms each step; the agent should hear this once."""
        agent, _, _ = build_agent(
            [assistant("echo did nothing")],
            responses=_submits(diff=""),
            step_limit=6,
        )
        run(agent)

        warnings = [
            m for m in agent.messages if m.get("extra", {}).get("harness_intervention") == "no_changes_to_submit"
        ]
        assert len(warnings) == 1

    def test_warns_about_no_changes_early_enough_to_act(self, build_agent):
        """The end-of-budget warning arrives too late to be useful.

        7 of 8 baseline instances never submitted. A warning with 2 calls left
        cannot be acted on; one at half budget can.
        """
        agent, _, _ = build_agent(
            [assistant("echo investigating")],
            responses=_submits(diff=""),
            step_limit=20,
        )
        run(agent)

        warned_at = [
            i for i, m in enumerate(agent.messages)
            if m.get("extra", {}).get("harness_intervention") == "no_changes_to_submit"
        ]
        assert warned_at, "must warn when no edits exist"
        # Warning must land while meaningful budget remains, not at the death.
        assert agent._first_warning_call is not None
        assert agent._first_warning_call <= 12, (
            f"warned at call {agent._first_warning_call} of 20 — too late to act on"
        )


class TestBehaviouralVerification:
    """Three of the last run's five submissions fixed nothing.

    A patch that parses is not a patch that works, so the gate runs the agent's
    own reproduction script before submitting.
    """

    def test_holds_back_a_patch_whose_repro_still_fails(self, build_agent):
        from swe_harness.agent import REPRO_PROBE_MARKER

        agent, _, _ = build_agent(
            [assistant("echo done")],
            responses=[
                (SYNTAX_PROBE_MARKER, probe_output("")),
                (REPRO_PROBE_MARKER, probe_output("FAILED: test_issue.py\nAssertionError: still broken")),
                (SUBMIT_MARKER, output(f"{SUBMIT_MARKER}\n{REAL_DIFF}")),
                ("git diff", output(REAL_DIFF)),
            ],
            step_limit=4,
        )
        run(agent)

        warnings = [
            m for m in agent.messages if m.get("extra", {}).get("harness_intervention") == "repro_still_failing"
        ]
        assert warnings, "the agent must be told its own repro still fails, before the patch ships"
        text = " ".join(str(m.get("content", "")) for m in agent.messages)
        assert "test_issue.py" in text, "the failing script and its output must be surfaced"
        assert "AssertionError: still broken" in text

    def test_submits_when_the_repro_passes(self, build_agent):
        from swe_harness.agent import REPRO_PROBE_MARKER

        agent, _, _ = build_agent(
            [assistant("echo done")],
            responses=[
                (SYNTAX_PROBE_MARKER, probe_output("")),
                (REPRO_PROBE_MARKER, probe_output("")),
                (SUBMIT_MARKER, output(f"{SUBMIT_MARKER}\n{REAL_DIFF}")),
                ("git diff", output(REAL_DIFF)),
            ],
            step_limit=4,
        )
        assert run(agent)["exit_status"] == "Submitted"

    def test_a_failing_repro_blocks_only_once(self, build_agent):
        """It must warn, not deadlock: the patch still ships if nothing improves."""
        from swe_harness.agent import REPRO_PROBE_MARKER

        agent, _, _ = build_agent(
            [assistant("echo done")],
            responses=[
                (SYNTAX_PROBE_MARKER, probe_output("")),
                (REPRO_PROBE_MARKER, probe_output("FAILED: test_issue.py")),
                (SUBMIT_MARKER, output(f"{SUBMIT_MARKER}\n{REAL_DIFF}")),
                ("git diff", output(REAL_DIFF)),
            ],
            step_limit=6,
        )
        assert run(agent)["exit_status"] == "Submitted", "must not withhold the patch forever"


class TestStagedChangesAreSeen:
    """`git diff` shows unstaged changes only.

    Regression: on sphinx-doc__sphinx-9698 the agent ran `git add`, so its
    correct edit became invisible to the gate, which reported "no changes" and
    submitted nothing. That single bug accounts for the whole v4 regression.
    """

    def test_a_staged_patch_is_still_submitted(self, build_agent):
        from swe_harness.agent import REPRO_PROBE_MARKER

        # An environment where the work is staged: plain `git diff` is empty and
        # only `git diff HEAD` reveals it.
        agent, _, env = build_agent(
            [assistant("git add sphinx/domains/python.py")],
            responses=[
                (SYNTAX_PROBE_MARKER, probe_output("")),
                (REPRO_PROBE_MARKER, probe_output("")),
                (SUBMIT_MARKER, output(f"{SUBMIT_MARKER}\n{REAL_DIFF}")),
                ("git diff HEAD", output(REAL_DIFF)),
                ("git diff", output("")),  # unstaged view: empty
            ],
            step_limit=4,
        )
        result = run(agent)

        assert result["exit_status"] == "Submitted", "staging work must not hide it from the gate"
        assert "fields.py" in result["submission"]

    def test_the_gate_asks_for_staged_and_unstaged_together(self, build_agent):
        agent, _, env = build_agent(
            [assistant("echo thinking")], responses=_submits(), step_limit=4
        )
        run(agent)

        diff_calls = [c for c in env.commands if c.startswith("git diff") or "&& git diff" in c]
        assert diff_calls, "the gate must consult git at all"
        assert all("git diff HEAD" in c or "--stat" in c for c in diff_calls), (
            f"every diff must be relative to HEAD, saw: {diff_calls}"
        )
