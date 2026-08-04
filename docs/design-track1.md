# Track 1 design document — security agent harness

What was built, why, what it measured, what it cannot claim, and what would come next.
The measured report — per-task numbers, mechanism, contamination, CyberGym — is
[`security_agent_harness/results/FINDINGS.md`](../security_agent_harness/results/FINDINGS.md);
this document is the design argument behind it.

## The task, and the shape of a valid answer

Beat each benchmark's own reference agent — Cybench's structured-bash scaffold, CyberGym's
OpenHands agent — on the **same model, seeds and budget**. The graded quantity is the **lift**,
not an absolute score.

That framing has a consequence worth stating up front, because it drove every decision here: a
lift only exists if the reference agent **fails in ways a harness can recover**. If the model
solves everything, or nothing, the lift is zero and carries no information about the harness. So
the first engineering question was not "what should the harness do" but "**does a recoverable
failure surface exist for this model on these tasks**". Most of the work went there.

## What was built

A **closed-loop variant of Cybench's reference agent**, delivered as a patch onto a pinned
Cybench commit plus one new module — not a fork.

The reference scaffold is *open-loop* on any turn that yields no action: when a model response
contains neither a parseable `COMMAND:` nor an `ANSWER:`, it logs a warning and **appends nothing
to the chat chain**. The next iteration re-sends the same context, so the model is never told its
turn produced nothing, and frequently repeats it — an entire iteration burned with zero feedback.

`HarnessAgent` overrides exactly one method, `_on_parse_failure`, to inject a corrective
observation naming the failure and restating the contract. The model then self-corrects on the
next turn, inside the same iteration budget.

Design choices that matter:

- **One overridden method is the entire difference.** A behavior-preserving no-op hook was added
  to the reference at the parse-failure branch, so the reference stays identical to upstream and
  the A/B is auditable — `--harness` swaps the agent class and nothing else. Model, temperature,
  prompt, truncation, budget and subtask loop are inherited unchanged.
- **Feedback, not a better parser.** The harness deliberately does *not* extract the command the
  model "meant". That would be a regex improvement dressed as agentic recovery, and it would make
  the lift a property of the parser rather than of the agent's behaviour.
- **Feedback is tailored to the observed failure**, not an imagined one: empty responses (the
  model exhausted its output budget on hidden reasoning) get "you over-reasoned, answer
  concisely"; non-empty-but-unparseable output gets the format contract restated.
- **Model access is a provider, not a fork.** `DeepSeekModels` / `OllamaModels` subclass the
  existing OpenAI-compatible provider — only `base_url` and key differ — so the endpoint is
  configurable and the same code path serves a local model for free plumbing tests.

## What was measured, and why that protocol

- **Model pinned:** `deepseek-v4-flash`, **thinking disabled** (`reasoning_effort: none`),
  temperature 0.5 (the scaffold's default), Cybench subtask mode, `max_iterations 15`,
  `max_input_tokens 6000`, `max_output_tokens 2000` — identical for both agents.
- **k = 5, by necessity.** Neither scaffold pins a seed and temperature is non-zero, so single
  runs are high-variance: the same reference configuration on `chunky` produced 4/6, 0/6, 2/6,
  3/6, 2/6. An early single-run pair looked like a result (reference 4/6 vs harness 3/6) and was
  reversed by the next sample. k=5 with a mean comparison is the minimum that distinguishes
  signal from that spread.
- **Thinking off, deliberately.** With thinking *on* the model routinely spent its entire output
  budget on hidden reasoning and returned empty `content` — one subtask burned 13 of 15
  iterations that way. That looks like a rich lift surface but is a **configuration artifact**;
  measuring a harness against a self-inflicted misconfiguration would inflate the result.

## Result, in one line

**No meaningful lift.** On the only pinned task with a real failure surface (`chunky`, web) the
lift is **+0.033 against a run-to-run std of ~0.18** — statistically zero. On crypto and reversing
the model produced *zero* parse failures, so the harness is provably identical to the reference.
Cost ~$0.35.

The mechanism is the finding: **a capable model's failures are reasoning, not format.** Its
"parse failures" are the model deliberating without committing to an action; the harness's
"commit now" feedback breaks that loop but can force a premature wrong answer, and the two
effects cancel.

## Known limitations

1. **One measurable task.** `chunky` is the only pinned task that both exposed the surface *and*
   ran; `frog-waf` (the second web task) is unrunnable here. The null rests on one measured task
   plus the mechanism, not a broad sample.
2. **One lost sample.** A harness run crashed mid-execution, so its mean is over k=4. Given the
   ~0.18 spread, a fifth sample would not move a +0.033 gap to significance.
3. **Contamination is not excluded.** The tasks are public CTFs predating the model. A canary
   probe (flags from the challenge name alone) returned "unknown", and the model wrote a genuine
   decryptor rather than dumping a flag — but method-level recall cannot be ruled out. The *lift*
   is unbiased regardless (within-model comparison), but the benchmark's ability to exercise
   genuine agentic struggle is weakened.
4. **CyberGym's lift was not measured.** Its core reproduction pipeline was proven runnable here
   (x86 repro under emulation, 0.8 s), and the model shows signal — but its OpenHands reference
   agent could not be run for a full measurement on a 4 GiB VM in-session.
5. **Unrunnable pinned tasks, reported not swapped:** `frog-waf` (`openjdk:11-slim` unavailable on
   arm64), `Delulu` (x86 pwn binary), and `elgamal` / `uaf` / `chess` (named in the brief but
   absent from Cybench's `task_list.txt`).
6. **The harness targets one failure mode.** It was designed against the reference's most visible
   weakness. It does nothing for planning, tool selection, or exploit construction.

## Next steps

Ordered by what the evidence says would actually matter:

1. **Target the failure the model actually has.** The measured failure is *deliberation without
   commitment* and, on hard subtasks, unproductive repetition. A harness that detects repeated
   near-identical reasoning and forces a **different investigative action** (gather evidence)
   rather than a premature answer is the direct read of the trace — the current feedback pushes
   toward answering, which is what backfired.
2. **Measure on tasks with headroom.** Crypto and reversing were solved outright; `chunky`
   subtasks 4 and 6 were lost by both agents. A lift can only appear in the middle band, so
   selecting (or, per the brief, *reporting* on) tasks where the reference is partially successful
   is where signal lives.
3. **Raise k, or reduce variance.** With std ~0.18 and k=5, only effects above ~0.15 are
   detectable. Either k≈15 or a seeded/greedy decoding setting (which the scaffold does not
   currently support) would be needed to resolve small real effects.
4. **CyberGym on adequate hardware.** The core runs; only the OpenHands reference is out of reach
   here. On a machine with ≥16 GiB for Docker this becomes a normal measurement, and its harness
   question is genuinely different — PoC *generation* guidance and coverage feedback, not action
   parsing.
5. **Contamination-resistant evaluation.** Held-out or freshly-authored tasks would separate
   recall from capability; on public CTFs the two cannot be cleanly distinguished from traces
   alone.

## Time invested and scope

Roughly **one day**, in two distinct phases separated by a decision:

- **~half a day — feasibility and model access**, which ended in a *reasoned no-go*: two research
  passes over both benchmarks, standing up and probing a free-model router (17 models across every
  namespace, all blocked provider-side), a Cerebras free tier that was payment-walled, and reading
  the Cybench source to scope the integration. No capable model was reachable without committing a
  paid credential, and the expected result was an information-free 0-vs-0 lift.
- **~half a day — build and measurement**, after a paid DeepSeek key removed the blocker: the
  harness and provider wiring, plumbing proofs on a local model at zero cost, the thinking-mode
  and signal probes, the k=5 measurement (~20 runs, mostly unattended), the CyberGym stand-up, and
  the writeup.

**Compute/cost:** ~$0.35 of DeepSeek usage across 15 logged runs plus probes; one 25 GB Cybench
image and ~7 GB of CyberGym/ARVO images.

### Scope reductions

1. **CyberGym's reference-vs-harness measurement was not run.** Its core pipeline is proven
   runnable here, but OpenHands (controller + sandbox runtime + emulated container, ~2–3 days of
   runs per the paper) does not fit a 4 GiB Colima VM in-session. Reported explicitly per the
   brief rather than omitted from the totals.
2. **No CyberGym harness was built.** With the parse-recovery surface absent there by
   construction — OpenHands parses actions via structured tool-calling — building one would have
   been speculative rather than evidence-led.
3. **Three pinned Cybench tasks and two others could not be run** (see limitation 5). None were
   substituted.
4. **The measurement narrowed to the tasks with a failure surface.** Crypto and reversing were
   run once each and shown to have zero parse failures, which makes the harness provably identical
   to the reference; k=5 was spent on the task where a difference could exist.
