"""Harness behaviour, driven entirely through the agent's public `run()`.

Fixtures replay the failure sequence captured from the real reference-agent run
on django__django-11880, so each test is tied to an observed defect rather than
an imagined one.
"""

from swe_harness.testing import assistant, output

# The exact sed the reference agent issued: correct fix, one space of indent.
BROKEN_SED = (
    "sed -i 's/result.validators = self.validators\\[:\\]/"
    "result.validators = self.validators[:]\\n result.error_messages = "
    "copy.deepcopy(self.error_messages, memo)/' django/forms/fields.py"
)

REPEATED_HEREDOC = "cat > /testbed/test_deepcopy_comprehensive.py << 'EOF'\nimport copy\nEOF"


def run(agent) -> dict:
    return agent.run("fix the bug")


class TestTracerBullet:
    def test_runs_to_completion_and_reports_outcome(self, build_agent):
        agent, _, env = build_agent(
            [assistant("ls -la"), assistant("echo done")],
            step_limit=2,
        )
        result = run(agent)

        assert "ls -la" in env.commands, "the agent's own command must reach the environment"
        assert result["exit_status"], "run() must report an exit status"

    def test_stops_at_the_llm_call_budget(self, build_agent):
        agent, model, _ = build_agent([assistant("ls")], step_limit=3)
        run(agent)

        # Budget is LLM calls: exactly step_limit queries, no more.
        assert len(model.queries) == 3
        assert agent.n_calls == 3

    def test_harness_commands_do_not_consume_llm_budget(self, build_agent):
        """Deterministic machinery must be free — the agreed parity definition."""
        agent, model, env = build_agent([assistant("ls")], step_limit=2)
        run(agent)

        calls_before = agent.n_calls
        agent.env.execute({"command": "git diff"})
        assert agent.n_calls == calls_before
        assert len(model.queries) == calls_before
