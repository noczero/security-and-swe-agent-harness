"""Recovery from the model's own malformed output.

Two measured deaths motivate this: a baseline instance ended at 10 of 40 calls
when a malformed tool call surfaced as a provider exception, and a harness
instance ended at 29 of 40 after three consecutive format errors.
"""

import pytest

from swe_harness.agent import MAX_FORMAT_ERRORS, QUERY_RETRIES
from swe_harness.testing import assistant, output
from tests.test_agent import run


class FlakyModel:
    """Raises a provider-style error for the first `failures` queries."""

    def __init__(self, failures, turn):
        self.failures = failures
        self.turn = turn
        self.queries = []
        self.config = type("C", (), {"model_dump": lambda self, **k: {}})()

    def query(self, messages, **_):
        self.queries.append(messages)
        if len(self.queries) <= self.failures:
            raise RuntimeError("Ollama_chatException - XML syntax error on line 54")
        return dict(self.turn)

    def format_message(self, **kwargs):
        return dict(kwargs)

    def format_observation_messages(self, message, outputs, template_vars=None):
        return [{"role": "tool", "content": str(o), "extra": {}} for o in outputs]

    def get_template_vars(self, **_):
        return {}

    def serialize(self):
        return {}


class TestQueryRetry:
    def test_survives_a_malformed_response_that_would_have_killed_the_run(self, build_agent):
        agent, _, _ = build_agent([assistant("ls")], step_limit=6)
        agent.model = FlakyModel(failures=1, turn=assistant("ls"))

        run(agent)  # must not raise

        retries = [m for m in agent.messages if m.get("extra", {}).get("harness_intervention") == "query_retry"]
        assert retries, "the agent should be told to reformat, not silently die"

    def test_gives_up_after_a_bounded_number_of_retries(self, build_agent):
        agent, _, _ = build_agent([assistant("ls")], step_limit=6)
        agent.model = FlakyModel(failures=99, turn=assistant("ls"))

        with pytest.raises(RuntimeError):
            run(agent)
        assert len(agent.model.queries) == QUERY_RETRIES + 1, "retries must be bounded"

    def test_retries_are_charged_to_the_budget(self, build_agent):
        """Each retry is a real model call, so parity with the baseline holds."""
        agent, _, _ = build_agent([assistant("ls")], step_limit=6)
        agent.model = FlakyModel(failures=1, turn=assistant("ls"))
        run(agent)

        assert agent.n_calls == len(agent.model.queries)


class TestFormatErrorTolerance:
    def test_harness_is_more_patient_than_the_reference_agent(self, build_agent):
        agent, _, _ = build_agent([assistant("ls")], step_limit=2)
        assert agent.config.max_consecutive_format_errors == MAX_FORMAT_ERRORS
        assert MAX_FORMAT_ERRORS > 3, "the reference agent's default of 3 ended a run at 29/40"

    def test_config_can_still_override_it(self, build_agent):
        agent, _, _ = build_agent([assistant("ls")], step_limit=2, max_consecutive_format_errors=1)
        assert agent.config.max_consecutive_format_errors == 1
