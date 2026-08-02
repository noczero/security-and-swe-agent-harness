import os
import sys
from pathlib import Path

# Keep mini-swe-agent's startup banner out of test output.
os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from swe_harness.agent import HarnessAgent  # noqa: E402
from swe_harness.testing import NullProgressManager, ScriptedEnvironment, ScriptedModel  # noqa: E402


@pytest.fixture
def build_agent():
    """Construct a harness agent over scripted collaborators.

    Every test drives the agent through this one seam — its public `run()` —
    and asserts on externally observable outcomes, never on internals.
    """

    def _build(turns, responses=None, default=None, step_limit=10, **config):
        model = ScriptedModel(turns)
        env = ScriptedEnvironment(responses=responses, default=default)
        agent = HarnessAgent(
            model,
            env,
            progress_manager=NullProgressManager(),
            instance_id="test-instance",
            system_template="You are a test agent.",
            instance_template="Task: {{task}}",
            step_limit=step_limit,
            cost_limit=0.0,
            **config,
        )
        return agent, model, env

    return _build
