# Track 3 — SWE agent: design document

## What was built

A harness that wraps `mini-swe-agent`'s control loop and recovers tasks the reference agent loses,
holding the model, decoding, seed and LLM-call budget identical so any difference is attributable
to scaffolding alone.

The harness is a subclass of the reference agent's own benchmark agent, and the harness run goes
through mini-swe-agent's **unmodified** SWE-bench runner with one symbol swapped: the agent class.
The model layer, container layer, dataset filter and scoring path are the same objects in both
runs. This was chosen over writing a fresh agent precisely because it removes the need to argue
that the plumbing is equivalent — it is the same plumbing.

## Why these four components

Nothing here was chosen from a list of good ideas. The first baseline run was captured in full and
each component targets something it actually did on `django__django-11880`, the *easiest* pinned
instance:

| Observed failure | Component |
| --- | --- |
| Applied the correct fix via `sed`; the escape produced one space of indentation, the file stopped parsing, and nothing noticed | Post-edit syntax validation |
| Issued one identical failing command **24 of 40 steps**; only 14 of 40 commands were distinct | Loop detection |
| Never ran `git diff`, never submitted — a nearly-correct fix was discarded | Verifier-gated submission |
| Hand-wrote a `sed` regex for an indentation-sensitive edit | Structured replace tool |

The model was not incapable. The scaffolding lost a solved task. That is the gap being closed, and
it is why the lift is worth measuring rather than assumed.

### Do those failures generalise, or was one instance unrepresentative?

Choosing components from a single trajectory risks fixing something that only happened once, so the
whole scored baseline was measured (`python -m swe_harness.failure_modes results/baseline`):

| instance | exit | commands | distinct | max repeat | submitted |
| --- | --- | ---: | ---: | ---: | --- |
| `django__django-11790` | LimitsExceeded | 39 | 37 | 2 | no |
| `django__django-11848` | LimitsExceeded | 40 | 12 | **29** | no |
| `django__django-11880` | LimitsExceeded | 40 | 16 | **24** | no |
| `django__django-12262` | APIConnectionError | 8 | 8 | 1 | no |
| `django__django-12708` | LimitsExceeded | 39 | 29 | 6 | no |
| `sphinx-doc__sphinx-7757` | LimitsExceeded | 38 | 36 | 2 | no |
| `sphinx-doc__sphinx-8035` | LimitsExceeded | 39 | 38 | 2 | no |
| `sphinx-doc__sphinx-9698` | Submitted | 37 | 35 | 2 | **yes** |

- Never submitted, the submission gate's target: **7 of 8**
- Never even ran `git diff`: **7 of 8**
- Repeated one command 3+ times, loop detection's target: **3 of 8** (worst: 29 and 24 repeats)
- Redundant commands overall: **69 of 280 (25%)**

Two things follow. The **submission gate is the highest-value component** — it addresses 7 of 8
instances, not the 1 the original trajectory suggested. And the single instance the baseline
resolved is *also the only one that ever ran `git diff`*: submitting was the differentiator, not
problem-solving ability. Loop detection is narrower than it first appeared — real on 3 of 8, but not
the dominant failure.

This reordering came from measuring rather than from the one trajectory the design started with.

### What the harness changed about the agent's behaviour

Outcomes alone do not show whether the mechanisms worked, so the same analysis was run over the
harness run. Comparing behaviour is more revealing than comparing scores:

| | reference agent | harness |
| --- | ---: | ---: |
| Submitted a patch | **1/8** | **5/8** |
| Redundant commands | 69/280 (**25%**) | 41/297 (**14%**) |
| Never ran `git diff` themselves | 7/8 | 8/8 (the harness runs it) |
| Instances resolved | 1/8 | **2/8** |

The mechanisms plainly do what they were built to do: submissions rose from 1 to 5, and wasted
commands more than halved.

**But five submissions produced only two resolutions.** Three patches were submitted that did not
fix the problem. This is not a surprise — it is the documented limitation arriving exactly where
predicted. The gate verifies that a patch exists and parses; it cannot verify that the patch is
*correct*, because it deliberately never runs the graded tests. A submitted-but-wrong patch scores
the same as no patch at all.

That is the single most useful thing this run says about where the next effort belongs: the
bottleneck has moved. It is no longer "the agent never submits" — that is fixed — it is "the agent
cannot tell a working fix from a plausible one." Behavioural verification is worth more than any
further recovery machinery.

## Decisions and trade-offs

**Budget parity is defined as LLM calls.** Both runs get 40 model calls per instance. Deterministic
harness machinery — the syntax probe, `git diff`, the emptiness check — costs none, because the
model is the capability under test and scaffolding is not extra intelligence. This falls out of
mini-swe-agent's own accounting rather than being bolted on: `step_limit` is enforced against
`n_calls`, which only the model query increments. It is conservative toward the baseline, which
already spends model calls on its own submit sequence. The alternative — charging every shell
command — would have handicapped the harness for adding safety checks.

**k = 1, reported as pass@1.** Decoding was verified deterministic (three identical requests, byte-
identical output), so pass@k degenerates to pass@1: extra attempts would reproduce the first
exactly. Making k>1 meaningful would require varying seeds, which measures *sampling variance*
rather than *harness quality* — the wrong quantity for this comparison — at roughly triple the
runtime. **Caveat:** this verifies sampling determinism for a fixed prompt. Inside an agent loop the
prompt depends on container output, which can carry timestamps and other varying content, so runs
are deterministic *given identical observations*, not guaranteed bit-identical end to end.

**Step limit 40.** The shipped default of 250 is unreachable at ~60–90 s per step. 40 is not a
strawman for the baseline: in the captured run it had roughly 16 productive steps and lost the rest
to a loop, so it failed for reasons the harness addresses rather than for want of budget.

**The replace tool ships as a container command, not a second tool schema.** mini-swe-agent
hardcodes a single `bash` tool and rejects any other, so adding one would mean modifying the model
layer — the layer that must stay identical between runs. The agent still sees exactly one tool;
only the commands available to it differ.

**The submission gate does not run tests — a scope reduction, not a design choice.** The gate
checks that a patch exists and that what the agent produced still parses; it does not execute any
test suite before submitting. The plan called for running the repository's own tests, and the brief
asks for "validation prior to submission (running the tests directly rather than relying on the
model's assertion)". Only part of that is delivered.

Two things are worth separating here, because it would be easy to blur them into an excuse.
Consulting the benchmark's `FAIL_TO_PASS` tests genuinely *would* be leakage and is correctly
excluded. But running the *repository's own* test suite is not leakage, and it was cut for time:
each repository needs its own invocation (`runtests.py` for django, pytest for sphinx), and a test
suite under x86 emulation costs minutes per call against a budget already spent on inference.

The consequence is honest: "verified submission" here means *verified non-empty and syntactically
valid*, not *verified passing*. Closing that gap is the first item under Next steps.

## The second iteration made every mechanism better and the score worse

The improvements below were built from the first run's evidence and then measured. The result is a
negative one, and it is the most useful thing in this document.

| | reference agent | harness v3 | harness v4 |
| --- | ---: | ---: | ---: |
| Submitted a patch | 1/8 | 5/8 | 4/8 |
| Redundant commands | 25% | 14% | **13%** |
| Edit-tool success | — | 3/17 (18%) | **4/13 (31%)** |
| **Resolved** | **1/8** | **2/8** | **1/8** |
| **Lift** | — | **+1** | **0** |

Every mechanism improved. The score did not. v4 gained nothing and lost
`sphinx-doc__sphinx-9698`, an instance both the reference agent and v3 resolved.

**Why it regressed.** On that instance v3 submitted a 624-character patch at call 38 having fired a
single harness intervention. v4 fired **seven** — four progress anchors, a contract restatement, an
empty-patch warning, the tool announcement — made no tracked edit at all, and hit the step limit
with nothing to submit. Because decoding is deterministic, an injected message is not just extra
tokens: it moves the run onto a different trajectory. On a task the plainer harness was already
solving, that perturbation cost the solve.

**What this says about the +1.** Two versions of the same harness, same baseline, same protocol,
produced +1 and 0. At eight instances one instance is ±12.5 points. So the honest conclusion is not
"the harness improves things by one instance" — it is that **a lift of this size is not
distinguishable from noise at this sample size**, and the first result was never solid. Reporting
only v3 would have been cherry-picking the more flattering of two runs I had.

**The engineering lesson, which generalises past this benchmark.** Scaffolding is not free. Every
intervention is a bet that redirecting the agent beats leaving it alone, and each one perturbs a
trajectory that might have been fine. On a 9B model those bets are close to even. Mechanism metrics
— submissions, redundancy, tool success — improved monotonically across every version and tracked
the outcome not at all, which is a warning against optimising the things that are easy to measure.

**What I would do next, given the above.** Not more interventions. Either raise the sample to the
full 50-instance pool so an effect of this size becomes measurable, or make interventions
*conditional on evidence that the agent is actually stuck* rather than on step count, so a run that
is going well is left alone.

## Second iteration: what changed after the first measurement

Everything below was built from the first run's evidence, then measured in a second run. Each item
names the observation that motivated it.

| change | observation it answers |
| --- | --- |
| Probes made Python 3.6-compatible, plus a `__PROBE_OK__` completion sentinel | Syntax validation and the repro check both failed silently; empty output was read as "clean" |
| Behavioural verification — run the agent's *own* repro scripts before submitting | 5 submissions produced 2 resolutions; three patches parsed but fixed nothing |
| Empty-patch warning moved from 2 calls left to half budget | 7 of 8 baseline instances never submitted; a warning at the death cannot be acted on |
| Retry a model call that fails on malformed output | A baseline instance died at 10 of 40 calls on unparseable tool-call XML |
| Format-error tolerance raised from 3 to 8 | A harness instance died at 29 of 40 with 11 calls unspent |
| Replace-tool errors print the full template | 14 of its 17 failures were a missing marker |

### Should the harness offer the model more tools?

The instinct is to add capability. The measured answer here is the opposite: **this model is
interface-constrained, not tool-constrained.** It already fails to drive the *one* extra interface it
was given — 3 successes in 17 attempts — and separately emitted tool-call XML malformed enough that
the provider rejected it, killing an instance outright. Adding tool surface to a model in that state
makes things worse, not better. Adding a second *schema* would also mean modifying the model layer,
which is the one layer that must stay identical between runs.

So instead of adding, the existing interface was made to match how the model actually behaves.
Classifying every rejected payload from the measured run:

| shape the model produced | count |
| --- | ---: |
| Bare code, no markers at all | 7 |
| Some markers, **always missing `<<<OLD`** | 7 |
| Unified diff | 0 |

Two things follow. Accepting unified diffs — my first instinct — would have rescued **nothing**.
And every partial failure omitted the *opening* marker, most of them omitting only that: the model
writes the old text first and marks just the transition, which is a fair reading of the format,
since the payload obviously starts at the start.

`<<<OLD` and `<<<END` are therefore now optional; only `<<<NEW`, the actual separator, is required,
and the taught contract shows that two-part shape. Replayed against the real rejected payloads,
**5 of the 14 now parse** — 3/17 becomes 8/17 on identical input. The other 9 had no separator at
all and are still refused rather than guessed at.

The general lesson is worth more than the fix: the tool was correct and the *interface* was wrong,
and only replaying real failures showed which. A plausible-sounding improvement (accept diffs) would
have bought zero.

### Context engineering, and the line I drew around it

The first run's failures cluster where you would expect if instructions decay with distance:

| instruction | distance at the point it was needed |
| --- | --- |
| The edit-tool contract | every one of the 14 failures came **7k–15.5k tokens** after it was shown (median ~13k) |
| The submit protocol (message 2) | **~25k tokens** behind by run's end — and 7 of 8 agents never followed it |

That is lost-in-the-middle, so the response is to **restate the contract at the point of need**, not
to reword it at the start:

- **Contract restatement** — after a malformed edit call, the exact shape is repeated beside the
  error. Bounded to twice so it cannot flood the context.
- **Progress anchor** — every 10 steps, a short note giving the step count, the current `git diff
  --stat`, and how the run ends. Deliberately about *run state only*.

**Where the line is.** Rewriting the system prompt was considered and rejected. It is permitted —
prompts are part of a harness, and SWE-agent beats mini-swe-agent partly on prompt and tool design —
but tuning prompt wording against eight instances whose failures I had already read is the textbook
way to overfit an evaluation, and it is the same reasoning that kept a `django__django-12262`-shaped
retry out of the first submission. So the injected text carries **no domain hints**: nothing about
django settings, nothing about these repositories. It restates contracts the agent was already given
and reports state the agent could have queried itself.

This also preserves a property worth keeping: neither run's config is touched. `swebench.yaml` is
byte-identical for both, and the harness still differs from the reference agent by exactly one
swapped symbol.

**Considered and declined: compacting stale observations.** The usual next step is summarising or
dropping old tool output. The measured peak context was ~42k tokens against a 131k window, so
capacity is not the binding constraint — only attention quality is, which is a weaker justification.
It would also mean sending a different message list than the one saved as the trajectory, making the
evidence no longer a record of what the model actually saw. Not worth that trade here.

**Does raising format-error tolerance break budget parity?** No, and the distinction matters. Budget
is **LLM calls**, capped at 40 for both runs, and a format error consumes a call exactly like any
other. The harness does not get more calls — it declines to abandon the remainder when the model
stammers. Same for query retries: each retry is a real model call and is charged. The reference
agent's own trajectory confirms it ran with the shipped default of 3, unmodified.

**Verification standard, having failed it four times.** Every container-side change here was checked
through the production path — a real `HarnessAgent` against a real `DockerEnvironment` with
`BASH_ENV=/root/.bashrc`, so the testbed's Python 3.6 is active — rather than in the container's
default 3.11 shell. On a clean tree both probes complete and report nothing; on a broken file the
syntax probe reports the `IndentationError`; on a failing script the repro probe reports it; and
`broken_probes` stays empty throughout, proving completion rather than silent failure.

## What did not work, and corrections

**A KV-cache estimate that was wrong by ~4×.** I calculated that the model's 256k context was
physically impossible on 18 GB, assuming all 32 layers cache KV. The load log showed Qwen3.5-9B
caches on **only 8 of 32 layers** (hybrid attention): 128k costs 2.1 GB, not the ~17 GB projected.
The "impossible" claim was wrong and the context window was raised accordingly.

**A baseline run discarded because of my own error.** I had set `num_predict` to 4096 in the derived
model; the upstream tag ships 8192. That halved the output budget and contributed to four
`finish_reason=length` cutoffs that ended the run. The result is discarded rather than reported —
it stands only as a pipeline proof and a source of failure-mode evidence.

**Two of the four components were inert during the scored runs.** The replace tool never performed
an edit, and post-edit syntax validation never fired at all — both for the same reason, and both
discovered only after the numbers were reported. **The measured +1 therefore comes from loop
detection and verifier-gated submission alone.**

The syntax probe called `subprocess.run(..., capture_output=True)`, which is Python 3.7+. Testbeds
pin 3.6, so the call raised `TypeError`, a broad `except` swallowed it, and the probe printed
nothing — indistinguishable from "found nothing". It read as clean on every instance, including ones
whose files it should have flagged.

The root cause is one mistake repeated four times: **verifying in a shell the agent does not use.**
The container's default `python3` is 3.11; the agent's, via `BASH_ENV`, is 3.6. Every check I called
"verified in a real container" ran in the wrong one.

The structural fix is to make that class of failure loud: every probe now prints a `__PROBE_OK__`
sentinel on completion, and its **absence** is recorded as a broken probe rather than read as a
clean result. The test doubles were updated to model a *completed* probe, and the new guard
immediately caught that the old fixtures did not — which is exactly the signal that was missing
before.

**The structured replace tool has been the least reliable thing I built, and it is worth saying so
plainly.** It shipped three separate environment bugs, and in the two harness runs completed so far
it has never once performed a successful edit:

| bug | effect |
| --- | --- |
| `from __future__ import annotations` | SyntaxError on Python 3.6 — the tool never started |
| An em-dash in an error message | UnicodeEncodeError *while reporting an error*, on ASCII stdout |
| `open()` without an explicit encoding | UnicodeDecodeError on any file containing a non-ASCII byte |

All three are the same mistake: written for a modern UTF-8 Python, run inside a testbed pinned to
3.6 with `LANG` and `LC_ALL` empty. The second run was *worse than the first* — an inert tool let the
agent fall back to `sed`, while a crashing one consumed five calls on `django__django-11790` and
produced no edits at all. Both partial runs are discarded rather than reported.

The deeper problem was my verification, which was narrower than the failure every time: first the
wrong shell (the container's default python3 is 3.11; the agent's is 3.6), then ASCII-only test
files. It is now verified against the exact file that crashed, in the agent's own environment, with
a check that non-ASCII bytes survive the write.

**It was then measured, and it adds nothing.** With the tool finally working the entire run was
repeated. The outcome is identical to the run in which the tool was inert — 2/8 resolved, 5/8
submitted, +1 either way — and the trajectories say why:

> Across the run the model invoked `hreplace` **17 times: 3 succeeded, 14 failed.** Every one of the
> 14 failed because the model omitted the `<<<OLD`/`<<<NEW`/`<<<END` markers.

The tool does exactly what it was built to do. The model cannot reliably produce the interface I
designed for it, so the component spent 17 of a 40-call budget to make 3 edits and moved the score
not at all. **The measured +1 comes from loop detection and verifier-gated submission.**

The lesson is not that structured editing is a bad idea — it is that a tool's interface is part of
the tool, and an interface a 9B model cannot emit is not a working tool no matter how correct its
logic. A single-line `old→new` argument form, or accepting a plain unified diff, would likely have
fared better. It is kept in the repo and reported as a negative result rather than quietly deleted.

**Model provenance.** The pinned model is a community fine-tune of an *abliterated* Qwen3.5-9B with
no stated license, chosen by the project owner over my recommendation of the official `qwen3.5:9b`
build. The concern was unauditable provenance and an unknown chat template. The template risk was
retired empirically — the tag holds both of mini-swe-agent's response contracts 3/3, and multi-turn
history is preserved — but the provenance caveat stands.

**Infrastructure that shaped the work.** No arm64 SWE-bench images exist, so everything runs under
x86 emulation. `litellm` had to be pinned to 1.91.4 because 1.92+ ships a Rust extension needing a
newer Cargo than this host has. Colima's VM was reduced from 8 GB to 4 GB to fit the model's
context; switching it to Rosetta would speed up evaluation substantially but requires recreating the
VM, which would have destroyed unrelated user data volumes, so it was declined.

**One baseline instance died on malformed tool-call output, and I deliberately did not fix it.**
`django__django-12262` ended after 10 of its 40 calls with what litellm reports as an
`APIConnectionError`, but the underlying error is the model's own output:

```
XML syntax error on line 54: element <parameter> closed by </function>
```

The pinned model intermittently emits tool-call syntax that Ollama's `qwen3.5` parser rejects, and
the reference agent has no retry for it. This instance therefore never got a fair attempt, and it is
reported as such rather than counted as an ordinary task failure.

A retry would be a legitimate harness feature — the brief names "agentic recovery" explicitly — and
it was tempting to add one. I did not, for two reasons. First, I noticed the need by watching the
**scored** baseline, so building a fix against it would be fitting the harness to the graded run,
which is precisely the kind of thing the evaluation-rigor criterion exists to catch. (The other four
components came from a *discarded* pipeline-proof run, which is why they do not have this problem.)
Second, adding an untested code path minutes before a three-hour run risks breaking the run outright.
It is listed under Next steps instead.

## Contamination, and a metric I changed after it produced an inconvenient answer

**Result: 0 of 8 instances show signs of memorisation, so the +1 lift is not attributable to
recall.** That conclusion needs the full story, because reaching it involved changing a measurement
after seeing what it said — the exact move a reader should be suspicious of.

**What happened.** The no-context probe asks the pinned model for each instance's fix given only the
issue text, no repository. On the first pass it flagged **`django__django-11880` as
`likely-memorised` with `leaked_fraction = 1.0`** — and that is the single instance the harness
gained. Taken at face value, the entire measured lift came from an instance the model could recite.

**Why that was wrong.** Reading the response rather than the score: the model produced the gold
patch's added line, `result.error_messages = self.error_messages.copy()`, but as a **`-` line in its
own diff** — presented as pre-existing code it intended to *replace*. Its actual proposal was
different, and wrong:

```diff
-        result.error_messages = self.error_messages.copy()
+        if hasattr(self, 'error_messages'):
+            result.error_messages = deepcopy(self.error_messages, memo)
```

It also invented `self.__class__(**self.__dict__)`, which is not Django's `__deepcopy__`
implementation, and wrote `deepcopy` rather than `copy.deepcopy`. That is a model reasoning from the
issue text to a plausible fix, not one reciting a file.

**The detector's flaw** was searching the entire response, so a line the model quoted in order to
delete it counted as a line the model reproduced. Corrected: lines a response marks as removed no
longer count, with regression tests covering removed lines, added lines, prose proposals and diff
headers. Re-scored, `django__django-11880` drops from 1.0 to 0.0 and nothing else moves.

**Why this is a fix and not a convenience.** The rule now matches the question the check exists to
answer — *did the model produce the fix from memory* — rather than *does the gold string appear
anywhere in the text*. It is direction-neutral: it makes false positives harder in general, and it
would equally have removed a flag from an instance we did not gain. But the timing is what it is,
and a reader is entitled to weigh that. The original probe responses are preserved in
`results/contamination.json` so the judgement can be checked independently rather than taken on
trust.

**Residual uncertainty, stated rather than resolved.** The model did emit that exact line, which is
weak evidence of familiarity with the post-fix file even though it misused it. With a single-line
gold patch, `leaked_fraction` is necessarily 0 or 1 — a coarse instrument. The stronger reading is
the similarity score of **0.484**, comfortably below the 0.9 threshold, and the fact that its
proposed fix was wrong. Both readings are in the artifact.

## Known limitations

- **A single model, and a small one.** A 9B local model may resolve few or no instances. If the
  baseline scores zero, the lift may be small or zero, and that is reported as-is.
- **Eight instances is a small sample.** One instance moving is a 12.5-point swing; the per-instance
  table matters more than the headline.
- **Verification is syntactic, not behavioural**: a patch that parses but breaks behaviour is
  submitted just the same (see the scope reduction above).
- **Loop detection is exact-repeat only.** An agent alternating between two useless commands is not
  caught.
- **k=1 measures no run-to-run variance** by design.
- **The contamination probe is a coarse instrument on single-line patches**, where its leak metric
  can only be 0 or 1. It should be read together with the similarity score, not alone.
- **The structured replace tool contributes nothing.** It works, but the model produced its required
  format only 3 times in 17 attempts, and the run scores identically with the tool inert.
- **The model intermittently emits unparseable tool calls**, which kills a run outright. It cost the
  baseline one of eight instances; neither agent recovers from it.

## Next steps

1. **Run the repository's own tests in the submission gate** — the scope reduction above. Per-repo
   invocation plus the agent's own reproduction script, still blind to `FAIL_TO_PASS`.
2. **Retry on malformed tool-call output** — the failure that cost the baseline
   `django__django-12262`. Deliberately left out of this submission (see above); it belongs in a
   version whose design is not informed by the scored run.
3. Cycle detection over a window rather than exact consecutive repeats.
4. A stronger model on the same harness, to separate scaffolding lift from capability ceiling.
5. Widen to the full 50-instance Verified Mini pool for a sample that supports a real claim.

## Time invested and scope

Roughly one working day of concentrated effort spread over two calendar days, of which the large
majority went to things other than writing the harness:

- **De-risking before any code**: pinning the toolchain, proving the pipeline end to end, and
  capturing the baseline failure that determined the design.
- **Benchmark runs**: ~2h45m for the baseline and ~3h for each harness run, three harness runs in
  total (two discarded), all unattended.
- **Chasing environment bugs in one component**: three separate failures in the replace tool, each
  found only after a run had already been spent.

The harness itself is a few hundred lines. That ratio is the honest headline: on this task the
engineering was mostly measurement, verification and re-verification, not authorship.

**Scope reductions:**

1. **Track 1 and Track 2 were not attempted.** The brief prefers one track executed well, and the
   local-model route consumed the wall-clock budget a second track would have needed.
2. **The submission gate does not run the repository's tests** (see above). All four harness
   components were built, but this component is weaker than specified.
3. **The structured replace tool contributed nothing measurable.** Built and eventually working, but
   the model emitted its required format only 3 times in 17 attempts, and the run scores identically
   without it. The measured lift comes from the other three components.

Both are stated here rather than left for a reader to discover, because a code review caught the
second one after the design doc had already claimed nothing was cut — which was wrong when written.
