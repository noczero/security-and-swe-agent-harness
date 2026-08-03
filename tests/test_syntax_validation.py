"""Post-edit syntax validation.

Replays the defect that lost the captured baseline run: the agent applied the
correct fix with a malformed `sed`, produced an IndentationError, never noticed,
and spent the rest of the run misreading the resulting symptom.
"""

from swe_harness.agent import SYNTAX_PROBE_MARKER
from swe_harness.testing import assistant, output, probe_output
from tests.test_agent import BROKEN_SED, run

BREAKAGE = "django/forms/fields.py:203: unindent does not match any outer indentation level"


class TestSyntaxValidation:
    def test_tells_the_agent_when_its_edit_broke_the_file(self, build_agent):
        agent, _, env = build_agent(
            [assistant(BROKEN_SED), assistant("echo next")],
            responses=[(SYNTAX_PROBE_MARKER, probe_output(BREAKAGE))],
            step_limit=2,
        )
        run(agent)

        injected = " ".join(str(m.get("content", "")) for m in agent.messages)
        assert "fields.py" in injected, "the broken file must be named"
        assert "unindent" in injected, "the actual parse error must be surfaced"

    def test_attributes_the_breakage_to_the_agents_own_edit(self, build_agent):
        agent, _, _ = build_agent(
            [assistant(BROKEN_SED), assistant("echo next")],
            responses=[(SYNTAX_PROBE_MARKER, probe_output(BREAKAGE))],
            step_limit=2,
        )
        run(agent)

        injected = " ".join(str(m.get("content", "")) for m in agent.messages).lower()
        assert "your last edit" in injected, "must attribute cause, not just report a symptom"

    def test_clean_edit_produces_no_warning(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("sed -i 's/a/b/' ok.py"), assistant("echo next")],
            responses=[(SYNTAX_PROBE_MARKER, probe_output(""))],
            step_limit=2,
        )
        run(agent)

        injected = " ".join(str(m.get("content", "")) for m in agent.messages).lower()
        assert "your last edit" not in injected, "no spurious warning on a valid edit"

    def test_probe_consumes_no_llm_budget(self, build_agent):
        agent, model, _ = build_agent(
            [assistant(BROKEN_SED)],
            responses=[(SYNTAX_PROBE_MARKER, probe_output(BREAKAGE))],
            step_limit=2,
        )
        run(agent)

        # Two model queries; the probes ran alongside them without costing calls.
        assert len(model.queries) == 2
        assert agent.n_calls == 2

    def test_reports_recovery_once_the_file_parses_again(self, build_agent):
        """Recovery is a useful signal, not silence."""
        agent, _, _ = build_agent(
            [assistant(BROKEN_SED), assistant("hreplace fields.py"), assistant("echo done")],
            responses=[(SYNTAX_PROBE_MARKER, [probe_output(BREAKAGE), probe_output()])],
            step_limit=3,
        )
        run(agent)

        injected = " ".join(str(m.get("content", "")) for m in agent.messages).lower()
        assert "parses again" in injected


class TestProbeCompletionGuard:
    """A probe that failed must not read as a probe that found nothing.

    Two components ran silently broken for entire benchmark runs because their
    container-side script crashed and the empty output looked like "clean".
    """

    def test_a_probe_that_did_not_complete_is_not_treated_as_clean(self, build_agent):
        agent, _, _ = build_agent(
            [assistant(BROKEN_SED), assistant("echo next")],
            # No sentinel: models a probe that crashed before finishing.
            responses=[(SYNTAX_PROBE_MARKER, output("Traceback: TypeError"))],
            step_limit=2,
        )
        run(agent)

        assert "syntax" in agent._broken_probes, "a crashed probe must be recorded, not ignored"
        text = " ".join(str(m.get("content", "")) for m in agent.messages).lower()
        assert "your last edit" not in text, "crashed probe output must not be reported as findings"

    def test_a_completed_probe_reporting_nothing_is_clean(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("sed -i 's/a/b/' ok.py"), assistant("echo next")],
            responses=[(SYNTAX_PROBE_MARKER, probe_output(""))],
            step_limit=2,
        )
        run(agent)

        assert "syntax" not in agent._broken_probes
