# Security-SWE Agent Harness and PII Model — Tracks 2 and 3

Two tracks were completed.

| | Track | Result |
| --- | --- | --- |
| **Track 3** | SWE agent beating the benchmark's own reference agent on identical model, seeds and budget | **2/8 vs 1/8 — lift +1**, no regressions |
| **Track 2** | Bilingual EN/KO PII detection and redaction, on-premises, no external API | **0.7947 exact-span F1** on held-out generators, vs **0.4625** for the strongest off-the-shelf model |

Track 1 was not attempted.

- Track 3 design doc: [`docs/design-track3.md`](docs/design-track3.md)
- Track 2 design doc: [`docs/design-track2.md`](docs/design-track2.md) · data card: [`DATA_CARD.md`](DATA_CARD.md)

---

# Track 2 — bilingual (EN/KO) PII detection and redaction

A fine-tuned `xlm-roberta-base` span tagger for seven PII types — `PER`, `RRN`, `PHONE`, `EMAIL`,
`ADDRESS`, `CARD`, `ORG` — across English, Korean and code-switched text. Trains in 27 minutes,
serves on **CPU** at **15.6 ms/sentence**, and makes **no network calls** at inference.

## Result

| set | what it measures | micro-F1 |
| --- | --- | ---: |
| `dev` | shares pools **and** scaffolds with training | **1.0000** ← *memorisation, not skill* |
| `gen` | held-out entity pools **and** held-out scaffolds | **0.7947** |
| `switched` | EN-KO code-switched, held-out pools | **0.7918** |
| `real` | public corpus rows quarantined from training *(by row, not by entity — see below)* | **0.7142** |

**The headline number is 0.7947, not 1.0000.** `dev` scored a perfect F1 on every single entity
type, and it is reported precisely so that nobody can quote it as model quality. The 0.21
dev-to-gen gap is the most useful measurement in the submission: it is how much of the perfect
score came from having seen those entities in those sentence frames.

### Against the off-the-shelf baseline

`fastino/gliner2-privacy-filter-PII-multi`, zero-shot, scored on the same sentences with the same
scorer:

| set | metric | GLiNER2 zero-shot | ours | difference |
| --- | --- | ---: | ---: | ---: |
| `gen` | **strict** (the graded rule) | 0.4625 | **0.7947** | **+0.3322** |
| `gen` | relaxed, overlap-only | **0.8939** | 0.8724 | −0.0215 |
| `switched` | **strict** | 0.5468 | **0.7918** | **+0.2451** |
| `switched` | relaxed | **0.8964** | 0.8862 | −0.0102 |
| `real` | **strict** | 0.4778 | **0.7142** | **+0.2365** |
| `real` | relaxed | 0.7808 | **0.8260** | +0.0452 |

Read the relaxed rows before the strict ones. **On two of three sets the off-the-shelf model finds
slightly more entities than ours does**, and on the third it is a wash. Our entire advantage is
that we cut them in the right place — which is exactly what exact-span scoring rewards, and exactly
what the Hangul pre-split was built to make possible. GLiNER2 represents spans at word level, so
for `김민수는` it can only emit the whole eojeol and the gold `김민수` is not expressible at all. It
scores **0.000 on RRN** across 61 instances — never once exactly right.

That is the honest shape of this result: **not a better detector, a correctly-bounded one.**

### Where it fails, and why

English generalises perfectly (1.000 on held-out pools *and* frames). Korean does not (0.686).
The whole gap is Korean, and within it:

| Korean type on `gen` | P | R | F1 |
| --- | ---: | ---: | ---: |
| PER | 0.883 | 0.976 | 0.927 |
| ADDRESS | 0.721 | 0.778 | 0.748 |
| PHONE | 0.399 | 1.000 | **0.570** |
| RRN | 0.476 | 0.164 | **0.244** |
| CARD | 0.750 | 0.118 | **0.203** |

Checked rather than guessed — running the trained model over the `gen` sentences and asking what
it predicted where an identifier should be:

```
RRN  gold occurrences: 61  -> predicted as: {'RRN': 21, 'PHONE': 40}
CARD gold occurrences: 109 -> predicted as: {'CARD': 66, 'PHONE': 43}
```

**Remove the cue word and the model falls back to "digit string = PHONE".** It learned *the number
that follows 주민등록번호*, not the RRN's structure. RRN, PHONE and CARD are generated rather than
drawn from a pool, so for those types `gen` differs from `dev` by the sentence scaffold alone —
their scores isolate frame memorisation exactly. Two scaffolds per type is too few. That is a
**data** finding, and it is the cheapest high-value fix available.

One caveat on `real` that belongs next to its number: it is quarantined **by row, not by entity**,
and a news corpus mentions the same people repeatedly — so it shares **315 entity surfaces** with
the training rows. Its 0.7142 measures unseen *sentences* about partly-seen *entities*. `gen` is
the set with the strong claim behind it; `real` is the set with the realistic text.

## Run it

```bash
uv sync --frozen

# build the data, train, and evaluate all four sets   (~28 min, MPS)
uv run --frozen python scripts/train_pii.py

# the off-the-shelf comparison, head to head          (~12 min, CPU)
uv run --frozen --group baseline python scripts/baseline_pii.py

# detect and redact — CPU only, no network
uv run --frozen python scripts/redact.py --text "김철수는 010-2345-6789 로 연락 주세요"
```

```
김철수는 010-2345-6789 로 연락 주세요
  -> [PER]는 [PHONE] 로 연락 주세요
     [  0:3  ] PER      김철수
     [  5:18 ] PHONE    010-2345-6789
```

Note the particle: the span stops at `김철수` and `는` survives redaction. Korean particles attach
with no space, so this is the whole difficulty of the task in one line.

**The trained weights are not committed** — a full fine-tune is a single 1.1 GB safetensors file
and GitHub rejects anything over 100 MB. The training command regenerates it exactly, and
`redact.py --weights <path>` runs against any local copy. This is the one packaging criterion not
met as written; see the design doc's scope section.

## What is pinned, and what was verified

| | |
| --- | --- |
| Base encoder | `FacebookAI/xlm-roberta-base` (MIT) |
| Seeds | one seed pins the generator, the train/GEN partition **and** training |
| Normalisation | **NFC, pinned. NFKC banned** — it turns `㈜한국` from 3 characters into 5 and shifts every later offset |
| Tokenization | Hangul pre-split to one unit per syllable, raising the exact-span ceiling from 97.1% to **100%** |
| Corpora | KLUE-NER and Few-NERD, both CC-BY-SA-4.0, PER/ORG only |
| Inference | CPU, offline — both enforced in code, both verified |

**Determinism was measured, not assumed** — with a CPU control, because without one "MPS did not
reproduce" could equally be a bug in our seeding:

| probe | result |
| --- | --- |
| Forward passes (CPU and MPS) | bitwise identical |
| Training 12 steps, seed 0, **MPS** | max parameter delta **9.96e-05** — **not reproducible** |
| Training 12 steps, seed 0, **CPU** control | **0.0** — reproducible |

So: **the trailing digits of every Track 2 number are noise.** Inference is exactly reproducible;
the training that produced it is not.

## Evidence

- [`results/pii/REPORT.md`](results/pii/REPORT.md) — all four sets side by side, per type, per bucket, with support
- [`results/pii/BASELINE.md`](results/pii/BASELINE.md) — the off-the-shelf comparison, strict and relaxed
- [`results/pii/REDACTION.md`](results/pii/REDACTION.md) — CLI output plus the offline and CPU-only verifications
- [`results/pii/metrics.json`](results/pii/metrics.json) · [`results/pii/data_manifest.json`](results/pii/data_manifest.json) — machine-readable, including which corpus rows were held out

## Two things the tests caught that prose had not

**`gen` was leaking.** The pool partition is asserted in code, and on its first execution the
assertion found `EN_ORGS` being used verbatim as complete entity surfaces — so `gen` had inherited
five organisation names straight from training. "Held-out generators" was written in the protocol,
the spec and the ticket, and it was false until something checked it.

**The seed was applied too late.** The determinism probe reported a divergence that looked like a
backend property. It was ours: the classification head is randomly initialised at construction and
`pin_seeds()` ran afterwards, leaving the run's most consequential random draw unpinned.

---

# Track 3 — SWE agent

Build an agent that beats the benchmark's own reference agent (`mini-swe-agent`) on a fixed set of
SWE-bench Verified instances, running **the same model, seeds and budget**. The graded quantity is
the **lift** between the two runs.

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

---

# Environment and tests

Dependencies are managed by [uv](https://docs.astral.sh/uv/) and locked in `uv.lock`, so
`uv sync --frozen` installs the exact package graph these numbers were produced with rather than
whatever resolves today. `--frozen` everywhere means a run can never silently drift from the lock.
The GLiNER2 baseline lives in an opt-in `baseline` dependency group, so the default environment is
unchanged from the one Track 3's numbers were measured in.

```bash
uv run --frozen pytest tests/ -q
```

**217 tests**, no Docker, no model and no network, running in about fourteen seconds.

For Track 3, every test drives the agent through its public `run()` and asserts on observable
outcomes, and the fixtures replay the *real* captured failure traces, so each test is tied to an
observed defect rather than an imagined one. The container-dependent parts — the syntax probe and
the replace tool — were additionally verified **inside the agent's own environment**
(`BASH_ENV=/root/.bashrc`, so the testbed's conda Python is active). That qualifier is
load-bearing: an earlier check ran in the container's *default* shell, where python3 is 3.11 rather
than the testbed's 3.6, and it passed while the real thing was broken on every call. Verifying next
to the real environment is not verifying it.

For Track 2, the load-bearing tests assert properties that prose cannot: that `gen` shares no entity
surface with the training generator, that every synthesised example survives pre-split → tag →
decode unchanged, and that batching does not change predictions.

# Documents

- [Track 2 design doc](docs/design-track2.md) — the architecture argument, the dev-to-gen gap, the
  precision/recall trade-off and why the shipped balance is not the right one
- [Track 2 data card](DATA_CARD.md) — how the data was built, licences, the KDPII contamination
  decision, known failure modes, and a research-hygiene incident recorded rather than deleted
- [Track 3 design doc](docs/design-track3.md) — what was built, trade-offs, what did not work
- Decision history lives in this repo's GitHub issues, including every correction to my own
  analysis: a KV-cache estimate wrong by 4x, a discarded baseline caused by my own misconfiguration,
  two discarded harness runs, a verification method that passed while the thing it verified was
  broken, and a leakage check that fired on a non-problem.
