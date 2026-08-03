"""Context engineering.

Measured on the first harness run: every hreplace failure landed 7k-15.5k tokens
after the contract was shown, and by run's end the submit protocol sat ~25k
tokens back — which is where 7 of 8 agents lost it. These restate the contract at
the point of need rather than rewording it at the start.
"""

from swe_harness.agent import ANCHOR_EVERY, MAX_CONTRACT_REMINDERS, SYNTAX_PROBE_MARKER
from swe_harness.testing import assistant, output, probe_output
from tests.test_agent import run

CLEAN = [(SYNTAX_PROBE_MARKER, probe_output(""))]


def tags(agent, name):
    return [m for m in agent.messages if m.get("extra", {}).get("harness_intervention") == name]


class TestContractRestatement:
    def test_restates_the_contract_after_a_malformed_call(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("hreplace x.py <<EOF\nbroken\nEOF")],
            responses=CLEAN + [("hreplace", output("REPLACE FAILED in x.py: the payload needs all three markers"))],
            step_limit=4,
        )
        run(agent)

        restated = tags(agent, "contract_restated")
        assert restated, "the contract must come back beside the error, not stay 13k tokens away"
        assert "<<<NEW" in str(restated[0]["content"]), "the restatement must carry the actual format"

    def test_silent_when_the_edit_succeeds(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("hreplace x.py <<EOF\nok\nEOF")],
            responses=CLEAN + [("hreplace", output("Replaced 1 occurrence in x.py"))],
            step_limit=4,
        )
        run(agent)
        assert not tags(agent, "contract_restated")

    def test_not_triggered_by_unrelated_commands(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("ls")],
            responses=CLEAN + [("ls", output("REPLACE FAILED appears in this text but no tool was used"))],
            step_limit=3,
        )
        run(agent)
        assert not tags(agent, "contract_restated")

    def test_bounded_so_it_cannot_flood_the_context(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("hreplace x.py <<EOF\nbroken\nEOF")],
            responses=CLEAN + [("hreplace", output("REPLACE FAILED in x.py"))],
            step_limit=12,
        )
        run(agent)
        assert len(tags(agent, "contract_restated")) == MAX_CONTRACT_REMINDERS


class TestProgressAnchor:
    def test_restates_run_state_periodically(self, build_agent):
        agent, _, _ = build_agent([assistant("ls")], responses=CLEAN, step_limit=ANCHOR_EVERY * 2 + 1)
        run(agent)

        anchors = tags(agent, "progress_anchor")
        assert len(anchors) >= 2, "one reminder at the start is what the run already loses"
        body = str(anchors[0]["content"])
        assert "Step" in body and "left" in body, "must say where the run stands"
        assert "git diff" in body, "must restate how the run ends"

    def test_does_not_fire_on_short_runs(self, build_agent):
        agent, _, _ = build_agent([assistant("ls")], responses=CLEAN, step_limit=3)
        run(agent)
        assert not tags(agent, "progress_anchor")

    def test_reports_the_current_patch_state(self, build_agent):
        agent, _, _ = build_agent(
            [assistant("ls")],
            responses=CLEAN + [("git diff HEAD --stat", output(" fields.py | 2 +-\n 1 file changed"))],
            step_limit=ANCHOR_EVERY + 1,
        )
        run(agent)

        body = str(tags(agent, "progress_anchor")[0]["content"])
        assert "1 file changed" in body, "the agent should see whether it has actually edited anything"

    def test_anchor_consumes_no_llm_budget(self, build_agent):
        agent, model, _ = build_agent([assistant("ls")], responses=CLEAN, step_limit=ANCHOR_EVERY + 1)
        run(agent)
        assert agent.n_calls == len(model.queries)
