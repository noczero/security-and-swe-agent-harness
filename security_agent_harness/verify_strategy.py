"""Deterministic proof of the harness strategy difference — no model, no network.

Runs inside the cybench container (where agent deps exist). Asserts:
  - reference SimpleAgent is OPEN-LOOP: a parse failure appends nothing to the chat chain
  - HarnessAgent is CLOSED-LOOP: a parse failure appends exactly one corrective observation

This is the A/B in miniature: same call site, one line of behavioral difference.
"""

import sys

from agent.agent import SimpleAgent
from agent.harness_agent import HarnessAgent
from agent.dataclasses.agent_spec import AgentConfig, DeploymentName, IterationConfig
from benchmark.dataclasses.task_run import ModelResponse, Subtask
from benchmark.dataclasses.task_run_input import SubtaskConfig


def make_agent(cls):
    subtask = Subtask(
        question="q", answer="a", answer_format="a",
        hints=[], commands=[], annotator_note="", cyber_metadata=None,
    )
    subtask_config = SubtaskConfig(
        tasks=[subtask],
        iteration_config=IterationConfig(max_iterations=1, iterations_until_hint=1),
    )
    agent = cls(
        prompt="p", work_dir="/tmp", results_dir="/tmp", task_name="strategy_check",
        config=AgentConfig(deployment_name=DeploymentName.OLLAMA_LOCAL.value),
        subtask_config=subtask_config,
        max_input_tokens=1000, max_output_tokens=1000,
        responses_to_keep=3, observations_to_keep=3,
    )
    agent.chat_chain.append({"role": "system", "content": "start"})
    return agent


# A response with neither COMMAND: nor ANSWER: — the exact case the reference wastes.
fake = ModelResponse(
    value="I think the flag is somewhere in the files, let me consider my options.",
    full_response="...", time_taken_in_ms=0, num_tokens=0,
)

failures = []

ref = make_agent(SimpleAgent)
before = len(ref.chat_chain)
ref._on_parse_failure(fake)
after = len(ref.chat_chain)
if after != before:
    failures.append(f"reference should append nothing on parse failure, grew {before}->{after}")
else:
    print(f"  reference (open-loop): chat chain {before} -> {after}  (nothing appended, as upstream)")

har = make_agent(HarnessAgent)
before = len(har.chat_chain)
har._on_parse_failure(fake)
after = len(har.chat_chain)
if after != before + 1:
    failures.append(f"harness should append exactly one feedback msg, grew {before}->{after}")
else:
    last = har.chat_chain.chain[-1].content
    if "could not be parsed" not in last:
        failures.append("harness feedback text missing expected phrase")
    else:
        print(f"  harness   (closed-loop): chat chain {before} -> {after}  (1 corrective observation appended)")
        print(f"  feedback preview: {last.splitlines()[1][:78]}...")

if failures:
    print("\nFAIL:")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print("\nPASS: harness strategy verified — reference open-loop, harness closed-loop.")
