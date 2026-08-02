"""Entry point for the harness run.

The comparison is only as good as its control, so this reuses mini-swe-agent's
own SWE-bench runner *unchanged* — same dataset load, same instance filter, same
container setup, same predictions and trajectory writing — and swaps exactly one
symbol: the agent class it instantiates. Anything that differs between the two
runs is therefore scaffolding, by construction.
"""

from __future__ import annotations

import minisweagent.run.benchmarks.swebench as swebench_runner

from swe_harness.agent import HarnessAgent


def main() -> None:
    swebench_runner.ProgressTrackingAgent = HarnessAgent
    swebench_runner.app()


if __name__ == "__main__":
    main()
