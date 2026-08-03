"""Loop detection.

Replays the second defect from the captured baseline run: of 40 commands only 14
were distinct, and one identical heredoc was issued 24 times, each failing the
same way. That single loop consumed 60% of the budget.
"""

from swe_harness.agent import SYNTAX_PROBE_MARKER
from swe_harness.testing import assistant, output, probe_output
from tests.test_agent import REPEATED_HEREDOC, run

FAILURE = output("ImproperlyConfigured: settings are not configured", returncode=1)


class TestLoopDetection:
    def test_interrupts_a_repeated_command(self, build_agent):
        agent, _, _ = build_agent(
            [assistant(REPEATED_HEREDOC)],  # ScriptedModel repeats the last turn forever
            responses=[(SYNTAX_PROBE_MARKER, probe_output("")), ("cat >", FAILURE)],
            step_limit=6,
        )
        run(agent)

        interventions = [
            m for m in agent.messages if m.get("extra", {}).get("harness_intervention") == "loop_detected"
        ]
        assert interventions, "a command repeated six times must be interrupted"

    def test_interruption_names_the_command_and_forbids_repeating_it(self, build_agent):
        agent, _, _ = build_agent(
            [assistant(REPEATED_HEREDOC)],
            responses=[(SYNTAX_PROBE_MARKER, probe_output("")), ("cat >", FAILURE)],
            step_limit=6,
        )
        run(agent)

        text = " ".join(str(m.get("content", "")) for m in agent.messages)
        assert "test_deepcopy_comprehensive.py" in text, "must name the repeated command"
        assert "do not" in text.lower() or "different" in text.lower(), "must demand a change of approach"

    def test_run_continues_after_an_interruption(self, build_agent):
        agent, model, _ = build_agent(
            [assistant(REPEATED_HEREDOC)],
            responses=[(SYNTAX_PROBE_MARKER, probe_output("")), ("cat >", FAILURE)],
            step_limit=6,
        )
        run(agent)

        # Interrupting must not abort: the full LLM budget is still available.
        assert agent.n_calls == 6, "interruption should not end the run early"

    def test_ignores_cosmetic_whitespace_differences(self, build_agent):
        spaced = REPEATED_HEREDOC.replace("cat >", "cat    >")
        agent, _, _ = build_agent(
            [assistant(REPEATED_HEREDOC), assistant(spaced), assistant(REPEATED_HEREDOC), assistant(spaced)],
            responses=[(SYNTAX_PROBE_MARKER, probe_output("")), ("cat", FAILURE)],
            step_limit=4,
        )
        run(agent)

        interventions = [
            m for m in agent.messages if m.get("extra", {}).get("harness_intervention") == "loop_detected"
        ]
        assert interventions, "whitespace-only differences are still the same command"

    def test_distinct_commands_do_not_trigger_it(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("ls"), assistant("cat a.py"), assistant("grep -r x ."), assistant("python -m pytest")],
            responses=[(SYNTAX_PROBE_MARKER, probe_output(""))],
            step_limit=4,
        )
        run(agent)

        interventions = [
            m for m in agent.messages if m.get("extra", {}).get("harness_intervention") == "loop_detected"
        ]
        assert not interventions, "genuine progress must not be interrupted"

    def test_intervention_is_recorded_for_auditing(self, build_agent):
        agent, _, _ = build_agent(
            [assistant(REPEATED_HEREDOC)],
            responses=[(SYNTAX_PROBE_MARKER, probe_output("")), ("cat >", FAILURE)],
            step_limit=6,
        )
        run(agent)

        tagged = [m for m in agent.messages if m.get("extra", {}).get("harness_intervention")]
        assert tagged, "interventions must be recoverable from the trajectory alone"
