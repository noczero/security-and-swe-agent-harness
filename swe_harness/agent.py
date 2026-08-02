"""The harness agent.

Subclasses mini-swe-agent's own benchmark agent so the model, container and
runner plumbing are byte-identical to the baseline; the only thing that differs
between the two runs is the scaffolding added here.

Budget note: mini-swe-agent enforces `step_limit` against `n_calls`, which is
incremented only in `query()`. Commands this harness runs itself go straight to
`env.execute` and so cost no LLM calls — which is exactly the agreed parity
definition (budget = LLM calls) rather than a special case bolted on.
"""

from __future__ import annotations

from minisweagent.run.benchmarks.utils.common import ProgressTrackingAgent


class HarnessAgent(ProgressTrackingAgent):
    """Reference-agent behaviour plus scaffolding that recovers lost tasks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
