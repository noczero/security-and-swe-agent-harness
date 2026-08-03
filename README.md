# Security-SWE Agent Harness and PII Model — Track 3 (SWE agent)

**Track completed: Track 3.** Build an agent that beats the benchmark's own reference agent
(`mini-swe-agent`) on a fixed set of SWE-bench Verified instances, running **the same model,
seeds and budget**. The graded quantity is the **lift** between the two runs.

Tracks 1 and 2 were not attempted — see [the design doc](docs/design-track3.md) for why.

## Result

| run | resolved (pass@1) | lift | notes |
| --- | --- | --- | --- |
| `mini-swe-agent` (reference agent, unmodified) | 1/8 | — | |
| Harness **v3** | 2/8 | **+1** | two components silently inert |
| Harness **v4** | 1/8 | 0 | **invalid** — a gate bug dropped a correct patch |
| Harness **v5** (final) | **2/8** | **+1** | all components working, no regressions |

**Headline: 2/8 vs the reference agent's 1/8 — a lift of +1, with no regressions.**
Per-instance table: [`results/LIFT.md`](results/LIFT.md). Contamination: **0 of 8 memorised**, so the
result is not attributable to recall.

The gained instance is `django__django-11880` in both valid runs. That consistency is the honest
strength and the honest limit of this result: **+1 replicated across two quite different harness
configurations**, but it is the *same single instance* each time, and at n=8 one instance is ±12.5
points. What is demonstrated is that the harness reliably converts one task the reference agent
loses — not that it is broadly better.

### What the harness actually changed

| | reference agent | harness v5 |
| --- | ---: | ---: |
| Submitted a patch | 1/8 | **5/8** |
| Redundant commands | 69/280 (25%) | **39/305 (13%)** |
| Edit-tool success | — | 4/13 (30%) |
| **Instances resolved** | **1/8** | **2/8** |

Submissions rose fivefold and wasted commands halved. Note that **five submissions still yield two
resolutions**: the gate verifies a patch exists, parses, and does not break the agent's own repro
script, but it cannot verify the patch is *correct*, since it deliberately never runs the graded
tests. That gap — plausible patches that do not fix the bug — is where the remaining headroom is.

### Two corrections worth reading

**v4 was not evidence about scaffolding.** I first reported its regression as showing "scaffolding is
not free" — that injected messages perturb a deterministic trajectory. Reading the trajectory instead
of theorising found the real cause: the agent ran `git add`, and the gate checked `git diff`, which
shows unstaged changes only, so a correct staged patch was invisible and the run submitted nothing.
Fixed by diffing against `HEAD`.

**And the fix is not why v5 recovered.** In v5 that instance never staged at all, so it never hit the
bug path. The fix removes a genuine patch-losing failure mode and is worth keeping, but the recovery
is not attributable to it — the trajectory simply differed. Claiming otherwise would be a tidier
story than the evidence supports.

## Reproduce

```bash
scripts/setup.sh                 # pinned toolchain + pinned model, one time
scripts/run_baseline.sh          # reference agent, unmodified   (~2h45m measured)
scripts/run_harness.sh           # our harness                   (~4h measured)
scripts/evaluate.sh results/baseline
scripts/evaluate.sh results/harness
uv run --frozen python -m swe_harness.finalize   # lift table + contamination report
```

Dependencies are managed by [uv](https://docs.astral.sh/uv/) and locked in `uv.lock`, so
`uv sync --frozen` installs the exact 111 packages these numbers were produced with rather than
whatever resolves today. `--frozen` everywhere means a run can never silently drift from the lock.

Each script pins everything it needs; no step depends on hand-editing. `scripts/evaluate.sh gold`
runs a gold-patch smoke test that proves the scoring path works before trusting any number from it.

## What is pinned

| | |
| --- | --- |
| Model | `SetneufPT/Qwen3.5-9B-Coder_Q4_256k_ABL_16GB-GPU` (Q4_K_M, weights blob `sha256-afb54ad4…`) |
| Served by | Ollama, locally — no external API at inference time |
| Decoding | `temperature 0`, `seed 0`, `top_p 1`, `top_k 0`, `num_ctx 131072`, `num_predict 8192` |
| Toolchain | `mini-swe-agent==2.4.6`, `swebench==4.1.0`, `litellm==1.91.4` — full graph in `uv.lock` |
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
uv run --frozen python -m swe_harness.failure_modes results/baseline results/harness
```

## Tests

```bash
uv run --frozen pytest tests/ -q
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
