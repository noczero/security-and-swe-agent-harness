# Security-SWE Agent Harness and PII Model — Track 3 (SWE agent)

**Track completed: Track 3.** Build an agent that beats the benchmark's own reference agent
(`mini-swe-agent`) on a fixed set of SWE-bench Verified instances, running **the same model,
seeds and budget**. The graded quantity is the **lift** between the two runs.

Tracks 1 and 2 were not attempted — see [the design doc](docs/design-track3.md) for why.

## Result

| | resolved (pass@1) |
| --- | --- |
| `mini-swe-agent` (reference agent, unmodified) | **1/8** |
| This harness | **2/8** |
| **Lift** | **+1**, no regressions |

Same model, decoding, seed, instance set and LLM-call budget in both runs; only the agent class
differs. Per-instance table: [`results/LIFT.md`](results/LIFT.md).

The gained instance is `django__django-11880` — the one whose failure the harness was designed from.
Its trajectory names the mechanism precisely: **the submission gate won it.** The run ends
`Submitted` at exactly 38 of 40 calls, which is the gate's trigger point, with a correctly indented
patch matching the gold fix. The baseline reached the same fix and threw it away by never running
`git diff`. Loop detection was not needed here — 34 of 36 commands were distinct.

**Read the mechanism numbers alongside the score**, because they say more than +1 does:

| | reference agent | harness |
| --- | ---: | ---: |
| Submitted a patch | 1/8 | **5/8** |
| Redundant commands | 69/280 (25%) | **41/297 (14%)** |
| Resolved | 1/8 | **2/8** |

Submissions rose from 1 to 5 while resolutions rose from 1 to 2 — so **three patches were submitted
that did not fix anything.** The gate can verify a patch exists and parses; it cannot verify the
patch is correct, because it deliberately never runs the graded tests. The bottleneck has moved from
"the agent never submits" to "the agent cannot tell a working fix from a plausible one." That is the
most useful thing this run says, and the [design doc](docs/design-track3.md) treats it as such.

### The fourth component contributed nothing, and that is the reported result

The structured replace tool took three attempts to work at all in a real testbed (see the
[design doc](docs/design-track3.md)). Once it worked, the run was repeated. The outcome:

| | replace tool inert | replace tool working |
| --- | ---: | ---: |
| Resolved | 2/8 | **2/8** |
| Submitted | 5/8 | **5/8** |
| Lift | +1 | **+1** |

**Identical.** And the reason is visible in the trajectories: across the whole run the model invoked
`hreplace` 17 times, of which **3 succeeded and 14 failed — every failure because the model omitted
the `<<<OLD`/`<<<NEW`/`<<<END` markers.** The tool does exactly what it was built to do; the model
cannot reliably drive the interface I designed for it. It spent 17 calls of a 40-call budget to make
3 edits, and moved the score not at all.

So **the measured +1 comes from loop detection and verifier-gated submission.** That is stated here
rather than left implicit, because "four components, +1 lift" would imply a contribution the
evidence does not support.

Worse, it was later found that **post-edit syntax validation was also inert** during those runs: its
container probe used a Python 3.7+ API while the testbeds pin 3.6, so it failed silently and read as
"nothing wrong" every time. Two of four components contributed nothing to the reported number. Both
are fixed and re-verified in the agent's real environment, and every probe now prints a completion
sentinel so a broken check can no longer masquerade as a passing one — but the reported +1 above was
produced without them.

### Contamination

**0 of 8 instances show signs of memorisation**, so the +1 is not attributable to recall.

Reaching that took correcting the detector *after* it flagged the one instance we gained — the model
had quoted the gold line as code it intended to **delete**, and the check counted quoting as
reproducing. The correction, the original flag, the reasoning, and the residual uncertainty are all
set out in the [design doc](docs/design-track3.md#contamination-and-a-metric-i-changed-after-it-produced-an-inconvenient-answer);
raw probe responses are in `results/contamination.json` so the judgement can be checked rather than
taken on trust.

## Reproduce

```bash
scripts/setup.sh                 # pinned toolchain + pinned model, one time
scripts/run_baseline.sh          # reference agent, unmodified   (~2h45m measured)
scripts/run_harness.sh           # our harness                   (~3h measured)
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
   missing or ambiguous targets. **Measured contribution: none** — the model produced its required
   format correctly only 3 times in 17 attempts. Kept in the repo and reported as a negative result
   rather than quietly removed.

The harness runs through mini-swe-agent's **unmodified** SWE-bench runner with exactly one symbol
swapped — the agent class. Everything else, including the model layer, is byte-identical between
the two runs, so any difference is scaffolding by construction.

## Evidence

`results/LIFT.md` — per-instance and overall, both runs, with the lift.
`results/contamination.json` — memorisation probe and patch-similarity audit, reported separately
from the lift.
`results/baseline/`, `results/harness/` — full logs, trajectories and predictions for both runs.

Regenerate the behavioural comparison from the trajectories:

```bash
.venv/bin/python -m swe_harness.failure_modes results/baseline results/harness
```

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

63 tests, no Docker, model or network, running in well under a second. Every test drives the agent
through its public `run()` and asserts on observable outcomes. The fixtures replay the *real*
captured failure traces, so each test is tied to an observed defect rather than an imagined one.

The container-dependent parts — the syntax probe and the replace tool — were additionally verified
**inside the agent's own environment** (`BASH_ENV=/root/.bashrc`, so the testbed's conda Python is
active). That qualifier is load-bearing: an earlier check ran in the container's *default* shell,
where python3 is 3.11 rather than the testbed's 3.6, and it passed while the real thing was broken
on every call. Verifying next to the real environment is not verifying it.

## Documents

- [Design doc](docs/design-track3.md) — what was built, trade-offs, what did not work, next steps
- Decision history lives in this repo's GitHub issues, including every correction to my own
  analysis: a KV-cache estimate wrong by 4x, a discarded baseline caused by my own misconfiguration,
  two discarded harness runs, and a verification method that passed while the thing it verified was
  broken.
