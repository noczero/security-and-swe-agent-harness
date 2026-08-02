"""Post-edit syntax validation.

Replays the defect that lost the captured baseline run: the agent applied the
correct fix with a malformed `sed`, produced an IndentationError, never noticed,
and spent the rest of the run misreading the resulting symptom.
"""

from swe_harness.agent import SYNTAX_PROBE_MARKER
from swe_harness.testing import assistant, output
from tests.test_agent import BROKEN_SED, run

BREAKAGE = "django/forms/fields.py:203: unindent does not match any outer indentation level"


def _broken_then_clean(*, broken_first: bool):
    """Environment where the syntax probe reports breakage, then cleanliness."""
    seen = {"n": 0}

    def probe_result():
        seen["n"] += 1
        if broken_first and seen["n"] == 1:
            return output(BREAKAGE)
        return output("")

    return probe_result


class TestSyntaxValidation:
    def test_tells_the_agent_when_its_edit_broke_the_file(self, build_agent):
        agent, _, env = build_agent(
            [assistant(BROKEN_SED), assistant("echo next")],
            responses=[(SYNTAX_PROBE_MARKER, output(BREAKAGE))],
            step_limit=2,
        )
        run(agent)

        injected = " ".join(str(m.get("content", "")) for m in agent.messages)
        assert "fields.py" in injected, "the broken file must be named"
        assert "unindent" in injected, "the actual parse error must be surfaced"

    def test_attributes_the_breakage_to_the_agents_own_edit(self, build_agent):
        agent, _, _ = build_agent(
            [assistant(BROKEN_SED), assistant("echo next")],
            responses=[(SYNTAX_PROBE_MARKER, output(BREAKAGE))],
            step_limit=2,
        )
        run(agent)

        injected = " ".join(str(m.get("content", "")) for m in agent.messages).lower()
        assert "your last edit" in injected, "must attribute cause, not just report a symptom"

    def test_clean_edit_produces_no_warning(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("sed -i 's/a/b/' ok.py"), assistant("echo next")],
            responses=[(SYNTAX_PROBE_MARKER, output(""))],
            step_limit=2,
        )
        run(agent)

        injected = " ".join(str(m.get("content", "")) for m in agent.messages).lower()
        assert "your last edit" not in injected, "no spurious warning on a valid edit"

    def test_probe_consumes_no_llm_budget(self, build_agent):
        agent, model, _ = build_agent(
            [assistant(BROKEN_SED)],
            responses=[(SYNTAX_PROBE_MARKER, output(BREAKAGE))],
            step_limit=2,
        )
        run(agent)

        # Two model queries; the probes ran alongside them without costing calls.
        assert len(model.queries) == 2
        assert agent.n_calls == 2

    def test_reports_recovery_once_the_file_parses_again(self, build_agent):
        probe = _broken_then_clean(broken_first=True)
        agent, _, env = build_agent(
            [assistant(BROKEN_SED), assistant("sed -i 's/x/y/' fields.py"), assistant("echo done")],
            step_limit=3,
        )
        env.responses = [(SYNTAX_PROBE_MARKER, output(BREAKAGE))]

        # First probe breaks, later probes are clean.
        original = env.execute

        def execute(action, cwd="", **kw):
            if SYNTAX_PROBE_MARKER in action.get("command", ""):
                return probe()
            return original(action, cwd, **kw)

        env.execute = execute
        run(agent)

        injected = " ".join(str(m.get("content", "")) for m in agent.messages).lower()
        assert "parses again" in injected, "recovery is a useful signal, not silence"
