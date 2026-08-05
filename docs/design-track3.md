# Track 3 — SWE agent: design document

## What we built

We built a harness around the control loop of `mini-swe-agent`. The harness recovers tasks that the
reference agent loses. The model, the decoding, the seed and the LLM-call budget stay identical, so
only the scaffold can cause a difference.

The harness is a subclass of the benchmark agent of the reference agent. The harness run goes through
the **unchanged** SWE-bench runner of mini-swe-agent, with one symbol replaced: the agent class. The
model layer, the container layer, the dataset filter and the scoring path are the same objects in
both runs. We selected this method instead of a new agent for one reason: it removes the need to
argue that the plumbing is equivalent. It is the same plumbing.

## Why we selected these four components

We selected nothing here from a list of good ideas. We captured the full first baseline run. Each
component is for something that the run did on `django__django-11880`, the *least difficult* pinned
instance:

| Observed failure | Component |
| --- | --- |
| It applied the correct fix with `sed`. The escape gave one space of indentation, the file stopped parsing, and nothing found the problem | A syntax check after each edit |
| It gave one identical failed command in **24 of 40 steps**. Only 14 of the 40 commands were different | Loop detection |
| It never ran `git diff`, and it never submitted. An almost correct fix was lost | Submission through a verifier gate |
| It wrote a `sed` regular expression by hand, for an edit that is sensitive to indentation | A structured replace tool |

The model was not incapable. The scaffold lost a task that the model solved. This is the gap that we
close, and it is why the lift is worth a measurement instead of an assumption.

### Do these failures apply generally, or was one instance not representative?

If we select the components from one trajectory, we can correct something that happened only one
time. So we measured the full scored baseline
(`python -m swe_harness.failure_modes results/baseline`):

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

- Never submitted, which is the target of the submission gate: **7 of 8**
- Never even ran `git diff`: **7 of 8**
- Repeated one command 3 or more times, which is the target of loop detection: **3 of 8** (the worst
  cases are 29 repeats and 24 repeats)
- Redundant commands in total: **69 of 280 (25%)**

Two results follow. The **submission gate is the component with the most value**, because it is for 7
of the 8 instances, and not for the 1 instance that the first trajectory showed. And the one instance
that the baseline resolved is *also the only instance that ran `git diff`*. The submission was the
difference, and not the ability to solve the problem. Loop detection is narrower than it first
appeared: it is real on 3 of 8, but it is not the primary failure.

This new order came from a measurement, and not from the one trajectory that started the design.

### What the harness changed in the behaviour of the agent

The results alone do not show if the mechanisms operate. So we ran the same analysis over the harness
run. A comparison of the behaviour gives more information than a comparison of the scores:

| | reference agent | harness |
| --- | ---: | ---: |
| Submitted a patch | **1/8** | **5/8** |
| Redundant commands | 69/280 (**25%**) | 39/305 (**13%**) |
| Never ran `git diff` themselves | 7/8 | 8/8 (the harness runs it) |
| Instances resolved | 1/8 | **2/8** |

The mechanisms clearly do what we built them to do. The submissions went from 1 to 5, and the wasted
commands decreased by more than half.

**But five submissions gave only two resolutions.** The agent submitted three patches that did not
correct the problem. This is not a surprise. It is the recorded limitation, and it occurs exactly
where we predicted. The gate verifies that a patch exists and that it parses. It cannot verify that
the patch is *correct*, because it deliberately never runs the graded tests. A patch that is
submitted but wrong gets the same score as no patch.

This is the most useful statement that the run makes about the next work: the bottleneck moved. It is
no longer "the agent never submits", because we corrected that. It is now "the agent cannot see the
difference between a fix that operates and a fix that looks correct". Behavioural verification has
more value than more recovery machinery.

## Decisions and trade-offs

**Budget parity is a count of LLM calls.** Both runs get 40 model calls for each instance. The
deterministic machinery of the harness — the syntax probe, `git diff` and the check for an empty
patch — costs no calls. The model is the capability under test, and a scaffold is not more
intelligence. This comes from the accounting of mini-swe-agent itself, and we did not add it:
`step_limit` applies against `n_calls`, and only the model query increases `n_calls`. This is
conservative toward the baseline, which already uses model calls for its own submit sequence. The
alternative is a charge for each shell command, and this would penalise the harness for its safety
checks.

**k = 1, reported as pass@1.** We verified that the decoding is deterministic (three identical
requests gave output that is identical byte for byte). So pass@k becomes pass@1: more attempts give
the same result as the first attempt. To make k>1 meaningful, we must change the seeds. This measures
the *variance of the sampling*, and not the *quality of the harness*. That is the wrong quantity for
this comparison, and it costs about three times the runtime. **Warning:** this verifies that the
sampling is deterministic for a fixed prompt. Inside an agent loop, the prompt depends on the output
of the container, which can contain timestamps and other content that changes. So the runs are
deterministic *if the observations are identical*. They are not guaranteed to be identical from end
to end.

**A step limit of 40.** The default of 250 is not possible at about 60–90 s for each step. 40 is not
unfair to the baseline: in the captured run, the baseline had about 16 productive steps and lost the
other steps to a loop. So it failed for the reasons that the harness corrects, and not because the
budget was too small.

**The replace tool is a container command, and not a second tool schema.** mini-swe-agent contains
one `bash` tool and refuses any other tool. To add a tool, we must change the model layer, and that
layer must stay identical between the runs. The agent still sees exactly one tool. Only the commands
that it can use are different.

**The submission gate does not run tests. This is a scope reduction, and not a design choice.** The
gate checks that a patch exists and that the output of the agent still parses. It runs no test suite
before it submits. The plan asked for the tests of the repository, and the brief asks for "validation
prior to submission (running the tests directly rather than relying on the model's assertion)". We
deliver only a part of this.

Two things here are different, and it is easy to make them look like one excuse. To use the
`FAIL_TO_PASS` tests of the benchmark *is* leakage, and we correctly exclude them. But to run the
test suite *of the repository* is not leakage. We removed it for time: each repository needs its own
command (`runtests.py` for django, pytest for sphinx), and a test suite under x86 emulation costs
minutes for each call, against a budget that inference already uses.

The consequence is clear: "verified submission" here means *verified to be not empty and correct in
syntax*. It does not mean *verified to pass*. To close this gap is the first item under Next steps.

## The v4 regression was my bug, and I almost published the wrong lesson

v4 scored 1/8 against 2/8 for v3, and lost `sphinx-doc__sphinx-9698`. I wrote up that regression as
evidence that **a scaffold is not free** — that added messages change a deterministic trajectory and
can cost a solved task. That is a clean and plausible conclusion, and it was **wrong**.

Then I read the trajectory instead of a theory. The agent made two *successful* edits to the correct
file, then ran `git add sphinx/domains/python.py`. My submission gate examined `git diff`, which
reports only the changes that are not staged. The staged file made the correct patch of the agent
invisible to the gate. The gate reported "no changes to submit" and ended the run with an empty
patch.

| | `git diff` | `git diff HEAD` |
| --- | ---: | ---: |
| Before the file is staged | 389 bytes | 389 bytes |
| After `git add` | **0 bytes** | **389 bytes** |

Exactly one instance of the eight used `git add`, and it is exactly the instance that regressed. Each
diff in the gate now runs against `HEAD`.

Two lessons are worth keeping. First, **the v4 score is not a measurement of the harness.** It
measures a harness that lost patches, so you must not read it as evidence about the design of an
intervention. Second, and this is less comfortable: a plausible mechanism ("determinism makes a
change costly") agreed with the data well enough that I published it. Only evidence at the level of
the trajectory separated it from a one-line bug. The habit that found it is the same habit that found
the contamination false positive: read the artifact, not the summary statistic.

## Second iteration: what changed after the first measurement

We built everything below from the evidence of the first run, then measured it in a second run. Each
item names the observation that caused it.

| change | the observation that it answers |
| --- | --- |
| The probes are now compatible with Python 3.6, and they print a `__PROBE_OK__` completion sentinel | The syntax check and the reproduction check both failed with no message. Empty output looked like "clean" |
| Behavioural verification — run the *own* reproduction scripts of the agent before it submits | 5 submissions gave 2 resolutions. Three patches parsed but corrected nothing |
| The empty-patch warning moved from 2 calls left to half of the budget | 7 of the 8 baseline instances never submitted. The agent cannot use a warning that comes at the end |
| Try a model call again if it fails on incorrect output | A baseline instance stopped at 10 of its 40 calls, on tool-call XML that the provider could not parse |
| The tolerance for format errors went from 3 to 8 | A harness instance stopped at 29 of 40, with 11 calls unused |
| The errors of the replace tool print the full template | 14 of its 17 failures were an absent marker |

### Must the harness give the model more tools?

The instinct is to add capability. But the measured answer is the opposite: **this model has a
constraint on the interface, not on the tools.** It already fails to use the *one* extra interface
that we gave it (3 successes in 17 attempts). It also wrote tool-call XML that was incorrect enough
that the provider refused it, and this ended an instance. To give more tool surface to a model in
that condition makes the result worse, not better. A second *schema* also means a change to the model
layer, and that is the one layer that must stay identical between the runs.

So instead of an addition, we made the interface that exists match the behaviour of the model. This
is the classification of each payload that the measured run refused:

| the shape that the model wrote | count |
| --- | ---: |
| Only code, with no markers | 7 |
| Some markers, but **`<<<OLD` is always absent** | 7 |
| A unified diff | 0 |

Two results follow. To accept unified diffs was my first instinct, and it would have recovered
**nothing**. And each partial failure omitted the *opening* marker. Most of them omitted only that
marker: the model writes the old text first and marks only the transition. This is a fair reading of
the format, because the payload clearly starts at the start.

So `<<<OLD` and `<<<END` are now optional. Only `<<<NEW`, the true separator, is necessary, and the
contract that we teach shows that two-part shape. We replayed the real refused payloads, and **5 of
the 14 now parse**: 3/17 becomes 8/17 on identical input. The other 9 had no separator, and the tool
still refuses them instead of a guess.

The general lesson has more value than the correction. The tool was correct and the *interface* was
wrong, and only a replay of the real failures showed which one. An improvement that sounds plausible
(accept diffs) would have given zero.

### Context engineering, and the limit that I set on it

The failures of the first run group where you expect them if the instructions become weaker with
distance:

| instruction | distance at the point where the agent needed it |
| --- | --- |
| The edit-tool contract | Each of the 14 failures came **7k–15.5k tokens** after the contract (the median is about 13k) |
| The submit protocol (message 2) | About **25k tokens** behind at the end of the run. And 7 of the 8 agents never obeyed it |

This is the lost-in-the-middle effect. So the response is to **give the contract again at the point
where the agent needs it**. The response is not to change the words at the start:

- **Contract restatement.** After an incorrect edit call, the harness repeats the exact shape next to
  the error. It does this a maximum of two times, so it cannot flood the context.
- **Progress anchor.** After each 10 steps, the harness gives a short note with the step count, the
  current `git diff --stat`, and how the run ends. It is deliberately about *the run state only*.

**Where the limit is.** We examined a rewrite of the system prompt and refused it. It is permitted,
because prompts are part of a harness, and SWE-agent gets a better score than mini-swe-agent partly
through the design of its prompt and tools. But to tune the words of a prompt against eight instances
whose failures I already read is the classic method to overfit an evaluation. This is the same reason
that kept a retry with the shape of `django__django-12262` out of the first submission. So the added
text carries **no domain hints**: nothing about django settings, and nothing about these
repositories. It gives contracts that the agent already had, and it reports state that the agent
could ask for itself.

This also keeps a property that is worth keeping: we touch the configuration of neither run.
`swebench.yaml` is identical byte for byte for both, and the harness is still different from the
reference agent by exactly one replaced symbol.

**Examined and refused: compaction of old observations.** The usual next step is to summarise or
remove old tool output. But the measured peak context was about 42k tokens against a 131k window, so
capacity is not the limit. Only the quality of the attention is, and that is a weaker reason. It also
means that we send a different message list from the list that we save as the trajectory, so the
evidence is no longer a record of what the model saw. The trade is not good enough here.

**Does a higher tolerance for format errors break budget parity?** No, and the difference is
important. The budget is a count of **LLM calls**, with a limit of 40 for both runs, and a format
error uses a call in the same way as any other call. The harness does not get more calls. It refuses
to abandon the remainder when the model makes an error. The same applies to query retries: each retry
is a real model call, and we charge for it. The trajectory of the reference agent confirms that it
ran with the default of 3, with no change.

**The verification standard, after I failed it four times.** We checked each container-side change
here through the production path: a real `HarnessAgent` against a real `DockerEnvironment` with
`BASH_ENV=/root/.bashrc`, which makes the Python 3.6 of the testbed active. We did not check it in
the default 3.11 shell of the container. On a clean tree, both probes complete and report nothing. On
a broken file, the syntax probe reports the `IndentationError`. On a script that fails, the
reproduction probe reports it. And `broken_probes` stays empty, which proves completion instead of a
silent failure.

## What did not work, and the corrections

**A KV-cache estimate that was wrong by about 4×.** I calculated that the 256k context of the model
was physically impossible on 18 GB. I assumed that all 32 layers cache KV. The load log showed that
Qwen3.5-9B caches on **only 8 of its 32 layers**, because it uses hybrid attention. So 128k costs
2.1 GB, and not the 17 GB that I calculated. The claim that it was "impossible" was wrong, and we
increased the context window.

**A baseline run that I discarded because of my own error.** I had set `num_predict` to 4096 in the
derived model, but the upstream tag has 8192. This made the output budget half of its correct value,
and it contributed to four `finish_reason=length` cutoffs that ended the run. We discard the result
instead of a report. It stands only as a proof of the pipeline and as a source of failure-mode
evidence.

**Two of the four components did not operate during the scored runs.** The replace tool never made an
edit, and the syntax check after each edit never operated. Both have the same cause, and we found
both only after we reported the numbers. **So the measured +1 comes from loop detection and the
verifier gate on the submission only.**

The syntax probe called `subprocess.run(..., capture_output=True)`, which needs Python 3.7 or later.
The testbeds pin 3.6, so the call raised a `TypeError`. A broad `except` hid the error, and the probe
printed nothing. This looks the same as "found nothing". It read as clean on each instance, and this
includes the instances whose files it must have reported.

The root cause is one mistake, repeated four times: **a verification in a shell that the agent does
not use.** The default `python3` of the container is 3.11. The Python of the agent, through
`BASH_ENV`, is 3.6. Each check that I called "verified in a real container" ran in the wrong shell.

The structural correction makes this class of failure loud. Each probe now prints a `__PROBE_OK__`
sentinel when it completes. If the sentinel is **absent**, we record a broken probe. We do not read
the result as clean. We updated the test doubles to model a probe that *completed*, and the new guard
immediately found that the old fixtures did not. That is exactly the signal that was absent before.

**The structured replace tool is the least reliable component that I built, and I must say this
plainly.** It shipped with three separate environment bugs. In the two harness runs that completed at
that time, it never made one successful edit:

| bug | effect |
| --- | --- |
| `from __future__ import annotations` | A SyntaxError on Python 3.6. The tool never started |
| An em-dash in an error message | A UnicodeEncodeError *while it reported an error*, on ASCII stdout |
| `open()` with no explicit encoding | A UnicodeDecodeError on each file with a byte that is not ASCII |

All three are the same mistake. I wrote them for a modern UTF-8 Python, and they run in a testbed
that pins 3.6 with `LANG` and `LC_ALL` empty. The second run was *worse than the first*. An inert
tool let the agent use `sed` instead. But a tool that crashes used five calls on
`django__django-11790` and made no edits. We discard both partial runs instead of a report.

The deeper problem was my verification, which was narrower than the failure each time. First it was
the wrong shell (the default python3 of the container is 3.11, and the Python of the agent is 3.6).
Then it was test files with ASCII only. We now verify against the exact file that crashed, in the own
environment of the agent, with a check that bytes which are not ASCII survive the write.

**We then measured the tool, and it adds nothing.** With the tool finally in operation, we repeated
the full run. The result is identical to the run in which the tool was inert: 2/8 resolved, 5/8
submitted, and +1 in both cases. The trajectories give the reason:

> Across the run, the model called `hreplace` **17 times: 3 succeeded and 14 failed.** Each of the 14
> failed because the model omitted the `<<<OLD`, `<<<NEW` and `<<<END` markers.

The tool does exactly what we built it to do. But the model cannot reliably write the interface that
I designed for it. So the component used 17 of a 40-call budget to make 3 edits, and it moved the
score by zero. **The measured +1 comes from loop detection and the verifier gate on the submission.**

The lesson is not that structured editing is a bad idea. The lesson is that the interface of a tool
is part of the tool. An interface that a 9B model cannot write is not a tool that operates, and the
correctness of its logic does not change this. A one-line `old→new` argument form, or a plain unified
diff, would probably have given a better result. We keep the tool in the repository and report it as
a negative result. We do not delete it without a record.

**Model provenance.** The pinned model is a community fine-tune of an *abliterated* Qwen3.5-9B with
no stated licence. The project owner selected it, and I had recommended the official `qwen3.5:9b`
build. My concern was provenance that we cannot audit, and an unknown chat template. We removed the
template risk with a measurement: the tag holds both response contracts of mini-swe-agent 3 times in
3, and it keeps the multi-turn history. But the warning about the provenance stays.

**Infrastructure that shaped the work.** There are no arm64 SWE-bench images, so everything runs
under x86 emulation. We had to pin `litellm` to 1.91.4, because 1.92 and later ship a Rust extension
that needs a newer Cargo than this host has. We decreased the Colima VM from 8 GB to 4 GB, to fit the
context of the model. A change to Rosetta makes the evaluation much faster, but it needs a new VM.
This destroys user data volumes that are not related to this work, so we refused it.

**One baseline instance stopped on incorrect tool-call output, and I deliberately did not correct
it.** `django__django-12262` ended after 10 of its 40 calls. litellm reports an
`APIConnectionError`, but the true error is the output of the model:

```
XML syntax error on line 54: element <parameter> closed by </function>
```

The pinned model sometimes writes tool-call syntax that the `qwen3.5` parser of Ollama refuses, and
the reference agent has no retry for it. So this instance never got a fair attempt. We report it as
such. We do not count it as an ordinary task failure.

A retry is a legitimate harness feature, and the brief names "agentic recovery" specifically. It was
attractive to add one. I did not, for two reasons. First, I saw the need when I watched the **scored**
baseline. To build a correction against it is to fit the harness to the graded run, and this is
exactly what the evaluation-rigor criterion must catch. (The other four components came from a
*discarded* pipeline-proof run, which is why they do not have this problem.) Second, a new and
untested code path minutes before a three-hour run can break the run. It is under Next steps instead.

## Contamination, and a metric that I changed after it gave an inconvenient answer

**Result: 0 of the 8 instances show signs of memorisation, so recall is not the cause of the +1
lift.** This conclusion needs the full history, because we changed a measurement after we saw its
result. A reader must be suspicious of exactly this move.

**What happened.** The no-context probe asks the pinned model for the fix of each instance, with the
issue text only and no repository. On the first pass, it marked **`django__django-11880` as
`likely-memorised` with `leaked_fraction = 1.0`**. And that is the one instance that the harness
gained. If we accept this, the full measured lift came from an instance that the model can recite.

**Why this was wrong.** We read the response instead of the score. The model wrote the added line of
the gold patch, `result.error_messages = self.error_messages.copy()`. But it wrote it as a **`-` line
in its own diff**, as existing code that it intended to *replace*. Its true proposal was different,
and wrong:

```diff
-        result.error_messages = self.error_messages.copy()
+        if hasattr(self, 'error_messages'):
+            result.error_messages = deepcopy(self.error_messages, memo)
```

It also invented `self.__class__(**self.__dict__)`, which is not the `__deepcopy__` implementation of
Django, and it wrote `deepcopy` instead of `copy.deepcopy`. This is a model that reasons from the
issue text to a plausible fix. It is not a model that recites a file.

**The fault in the detector** was a search of the full response. So a line that the model quoted in
order to delete it counted as a line that the model reproduced. The correction: lines that a response
marks as removed no longer count. Regression tests cover removed lines, added lines, prose proposals
and diff headers. After the new score, `django__django-11880` goes from 1.0 to 0.0, and nothing else
moves.

**Why this is a correction and not a convenience.** The rule now matches the question that the check
must answer — *did the model make the fix from memory* — instead of *does the gold string occur
anywhere in the text*. It is neutral in direction: it makes false positives more difficult in
general, and it would equally have removed a mark from an instance that we did not gain. But the
timing is what it is, and a reader has the right to weigh that. We keep the original probe responses
in `results/contamination.json`, so you can check the judgement independently instead of trust it.

**The final run gave the opposite case, and the two signals showed their value.** The harness patch
for `sphinx-doc__sphinx-9698` scored **1.0** against gold, so the check marked it as suspicious. But
the no-context probe for the same instance scored **0.0**: with no repository, the model cannot make
the fix. Memorisation shows in the probe. So the reading is that the agent solved the task and
arrived at the canonical fix. This is a good result with an alarming number. Two independent signals
make this difference visible. Each signal alone gives a wrong result, and in opposite directions.

**Remaining uncertainty, stated and not resolved.** The model did write that exact line. This is weak
evidence that it knows the file after the fix, although it used the line incorrectly. With a gold
patch of one line, `leaked_fraction` must be 0 or 1, so it is a coarse instrument. The stronger
reading is the similarity score of **0.484**, which is well below the threshold of 0.9, and the fact
that its proposed fix was wrong. The artifact contains both readings.

## Known limitations

- **One model, and a small one.** A 9B local model can resolve few instances, or none. If the
  baseline scores zero, the lift can be small or zero, and we report it as it is.
- **Eight instances is a small sample.** One instance that moves is a change of 12.5 points. The
  table for each instance is more important than the headline.
- **The verification is syntactic, and not behavioural.** The harness submits a patch that parses but
  breaks the behaviour in the same way (see the scope reduction above).
- **Loop detection finds exact repeats only.** It does not find an agent that alternates between two
  commands that give nothing.
- **k=1 measures no run-to-run variance.** This is by design.
- **The contamination probe is a coarse instrument on a patch of one line**, where its leak metric
  can be only 0 or 1. You must read it together with the similarity score, and not alone.
- **The structured replace tool gives nothing.** It operates, but the model wrote its necessary
  format only 3 times in 17 attempts. The run gives the same score with the tool inert.
- **The model sometimes writes tool calls that the parser refuses**, and this ends a run. It cost the
  baseline one of its eight instances, and neither agent recovers from it.

## Next steps

1. **Run the own tests of the repository in the submission gate.** This is the scope reduction above.
   It needs a command for each repository, and the own reproduction script of the agent. It stays
   blind to `FAIL_TO_PASS`.
2. **Try again after incorrect tool-call output.** This is the failure that cost the baseline
   `django__django-12262`. We deliberately left it out of this submission (see above). It belongs in
   a version whose design does not come from the scored run.
3. Cycle detection across a window, instead of exact repeats one after the other.
4. A stronger model on the same harness, to separate the scaffold lift from the capability limit.
5. The full 50-instance Verified Mini pool, for a sample that supports a real claim.

## Time and scope

The work took about one day of concentrated effort, across two calendar days. Most of the time went
to work other than the harness:

- **Risk reduction before any code.** We pinned the toolchain, proved the pipeline from end to end,
  and captured the baseline failure that decided the design.
- **Benchmark runs.** About 2 h 45 min for the baseline, and about 3 h for each harness run. There
  were three harness runs in total, and we discarded two. They need no operator.
- **Environment bugs in one component.** Three separate failures in the replace tool, and we found
  each one only after a run was complete.

The harness is a few hundred lines. That ratio is the true headline: on this task, the engineering
was mostly measurement, verification and re-verification. It was not mostly authorship.

**Scope reductions:**

1. **We did Track 1 and Track 2 after this track finished.** See
   [`docs/design-track2.md`](design-track2.md) and [`docs/design-track1.md`](design-track1.md). This
   item first read "Track 1 and Track 2 were not attempted", then "Track 1 was not attempted". Each
   was true when we wrote it. We correct the line here, and we do not rewrite it without a record.
2. **The submission gate does not run the tests of the repository** (see above). We built all four
   harness components, but this component is weaker than the specification.
3. **The structured replace tool gave no measurable improvement.** We built it, and it finally
   operates. But the model wrote its necessary format only 3 times in 17 attempts, and the run gives
   the same score without it. The other three components give the measured lift.

We state these here. We do not leave them for a reader to find. A code review found the second item
after this design doc had already claimed that we cut nothing, and that claim was wrong when we wrote
it.
