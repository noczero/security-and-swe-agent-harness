# Security-SWE Agent Harness and PII Model — Track 3 (SWE agent)

**Track completed: Track 3.** Build an agent that beats the benchmark's own reference agent
(`mini-swe-agent`) on a fixed set of SWE-bench Verified instances, running **the same model,
seeds and budget**. The graded quantity is the **lift** between the two runs.

Tracks 1 and 2 were not attempted — see [the design doc](docs/design-track3.md) for why.

> **Status: runs in progress.** The harness is built and tested; the baseline and harness runs
> are executing. `results/LIFT.md` holds the headline table once both are scored. Numbers are
> not reported here until they exist — see [Results](#results).

## Reproduce

```bash
scripts/setup.sh                 # pinned toolchain + pinned model, one time
scripts/run_baseline.sh          # reference agent, unmodified   (~6 h)
scripts/run_harness.sh           # our harness                   (~6 h)
scripts/evaluate.sh results/baseline
scripts/evaluate.sh results/harness
.venv/bin/python -m swe_harness.finalize    # lift table + contamination report
```

Each script pins everything it needs; no step depends on hand-editing. `scripts/evaluate.sh gold`
runs a gold-patch smoke test that proves the scoring path works before trusting any number from it.

## What is pinned

| | |
| --- | --- |
| Model | `SetneufPT/Qwen3.5-9B-Coder_Q4_256k_ABL_16GB-GPU` (Q4_K_M, weights blob `sha256-afb54ad4…`) |
| Served by | Ollama, locally — no external API at inference time |
| Decoding | `temperature 0`, `seed 0`, `top_p 1`, `top_k 0`, `num_ctx 131072`, `num_predict 8192` |
| Toolchain | `mini-swe-agent==2.4.6`, `swebench==4.1.0`, `litellm==1.91.4` |
| Instances | 8 from SWE-bench Verified Mini — see [`config/instances.txt`](config/instances.txt) |
| Protocol | k=1 (pass@1), `step_limit` 40, budget = 40 LLM calls per instance, both runs |

Decoding is pinned in [`env/Modelfile`](env/Modelfile) as a derived Ollama tag, so the pin is a
build artifact rather than a command-line flag that can be forgotten. The upstream tag ships
`temperature 0.6` and `num_ctx 256000`; both would have made runs non-reproducible.

**Determinism is verified, not assumed:** three identical requests returned byte-identical output
(same SHA-256, 7,582 chars). That is why k=1 — with deterministic decoding, pass@k collapses to
pass@1, so extra attempts would reproduce the first exactly. See the design doc for the caveat.

## The harness

The reference agent loses tasks this model can actually solve. On `django__django-11880` — the
*easiest* pinned instance — it found the correct fix, applied it with a malformed `sed` that left
the file unparseable, never noticed, repeated one identical failing command 24 times out of 40
steps, and never submitted. Four components, each targeting an observed failure:

1. **Post-edit syntax validation** — asks git which files changed and parses them, so a broken
   edit is reported immediately instead of poisoning every later step.
2. **Loop detection** — interrupts after 3 identical commands, naming the command and demanding a
   different approach.
3. **Verifier-gated submission** — reserves budget, produces the diff itself, refuses an empty or
   unparseable patch, then submits.
4. **Structured replace tool** — exact-match edits with indentation preserved, failing loudly on
   missing or ambiguous targets, so the agent need not hand-write `sed`.

The harness runs through mini-swe-agent's **unmodified** SWE-bench runner with exactly one symbol
swapped — the agent class. Everything else, including the model layer, is byte-identical between
the two runs, so any difference is scaffolding by construction.

## Results

`results/LIFT.md` — per-instance and overall, both runs, with the lift.
`results/contamination.json` — memorisation probe and patch-similarity audit, reported separately
from the lift.
`results/baseline/`, `results/harness/` — full logs, trajectories and predictions for both runs.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

50 tests, no Docker, model or network, running in well under a second. Every test drives the agent
through its public `run()` and asserts on observable outcomes. The fixtures replay the *real*
captured failure traces, so each test is tied to an observed defect rather than an imagined one.
The syntax probe and the replace tool were additionally verified inside a real container.

## Documents

- [Design doc](docs/design-track3.md) — what was built, trade-offs, what did not work, next steps
- Decision history lives in this repo's GitHub issues, including two corrections to my own analysis
