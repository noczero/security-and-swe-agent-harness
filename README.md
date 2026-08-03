# Security-SWE Agent Harness and PII Model — Track 3 (SWE agent)

**Track completed: Track 3.** Build an agent that beats the benchmark's own reference agent
(`mini-swe-agent`) on a fixed set of SWE-bench Verified instances, running **the same model,
seeds and budget**. The graded quantity is the **lift** between the two runs.

Tracks 1 and 2 were not attempted — see [the design doc](docs/design-track3.md) for why.

## Result

| run | resolved (pass@1) | lift |
| --- | --- | --- |
| `mini-swe-agent` (reference agent, unmodified) | 1/8 | — |
| Harness **v3** — two components silently inert | **2/8** | **+1** |
| Harness **v4** — all four components working | **1/8** | **0** |

**The headline is the final harness: 1/8 against the reference agent's 1/8, a lift of 0.**
It resolved `django__django-11880`, which the reference agent lost, and regressed on
`sphinx-doc__sphinx-9698`, which the reference agent solved. Per-instance table:
[`results/LIFT.md`](results/LIFT.md).

The v3 row is reported rather than quietly dropped, because it is the more interesting number and
reporting only the better one would be cherry-picking. **Two versions of the same harness, measured
against the same baseline under the same protocol, produced +1 and 0.** At eight instances one
instance is ±12.5 points, so the honest reading is that **this lift is not distinguishable from
noise**, and the earlier "+1" was never a solid result.

### Why v4 regressed: a bug in my gate, not a property of scaffolding

I first reported that v4's regression showed "scaffolding is not free" — that injected messages
perturbed a deterministic trajectory and cost the solve. **That explanation was wrong**, and reading
the trajectory rather than theorising found the real cause.

On `sphinx-doc__sphinx-9698` the agent made two *successful* edits to the right file, then ran:

```
cd /testbed && git add sphinx/domains/python.py && git diff --cached
```

My gate checked `git diff`, which reports **unstaged** changes only. Once the agent staged its work,
`git diff` returned empty, the gate concluded "no changes to submit", and the run ended with an empty
patch while a correct one sat in the index. Demonstrated in a container:

| | `git diff` | `git diff HEAD` |
| --- | ---: | ---: |
| Before staging | 389 bytes | 389 bytes |
| After `git add` | **0 bytes** | **389 bytes** |

Exactly **one of eight** instances used `git add`, and it is exactly the one that regressed. Every
diff in the gate is now taken against `HEAD`, which covers staged and unstaged alike, with
regression tests.

**So v4's 1/8 is not a valid measurement of the harness** — it measures a harness with a patch-losing
bug. The mechanism numbers below stand, but the conclusion I drew from the score does not, and
"scaffolding is not free" was not supported by the evidence I had.

| | reference agent | harness v3 | harness v4 |
| --- | ---: | ---: | ---: |
| Submitted a patch | 1/8 | 5/8 | 4/8 |
| Redundant commands | 69/280 (25%) | 41/297 (14%) | **40/310 (13%)** |
| Edit-tool success | — | 3/17 (18%) | **4/13 (31%)** |
| **Instances resolved** | **1/8** | **2/8** | **1/8 (bug-affected)** |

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
   missing or ambiguous targets. Its first interface was one the model could not drive (3 successes
   in 17). Refitting it to the shape the model actually writes lifted that to 4 in 13 — **but the
   run still resolved fewer instances**, so a better tool did not mean a better score.

Two later additions, both measured: **behavioural verification** (running the agent's own
reproduction scripts before submitting) and **context engineering** (restating the edit contract
after a malformed call, plus a progress anchor every 10 steps). See the design doc.

The harness runs through mini-swe-agent's **unmodified** SWE-bench runner with exactly one symbol
swapped — the agent class. Everything else, including the model layer, is byte-identical between
the two runs, so any difference is scaffolding by construction.

## Evidence

`results/LIFT.md` — per-instance and overall, both runs, with the lift.
`results/contamination.json` — memorisation probe and patch-similarity audit, reported separately
from the lift.
`results/baseline/` — reference agent. `results/harness/` — final harness (v4).
`results/harness-v3-two-components-inert/` — the earlier harness that scored 2/8, kept because its
number is reported above and should be checkable.
`results/discarded/` — runs excluded from reporting, with reasons in the design doc.

Regenerate the behavioural comparison from the trajectories:

```bash
.venv/bin/python -m swe_harness.failure_modes results/baseline results/harness
```

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

93 tests, no Docker, model or network, running in well under a second. Every test drives the agent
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
