# Track 1 design document — security agent harness

This document gives what we built, the reasons, what we measured, what we cannot claim, and the next
steps. The measured report is
[`security_agent_harness/results/FINDINGS.md`](../security_agent_harness/results/FINDINGS.md), which
gives the numbers for each task, the mechanism, the contamination and CyberGym. This document is the
design argument behind that report.

## The task, and the shape of a valid answer

The task is to get a better score than the reference agent of each benchmark: the structured-bash
scaffold of Cybench, and the OpenHands agent of CyberGym. The agents use the **same model, the same
seeds and the same budget**. The graded quantity is the **lift**, and not an absolute score.

This has an important consequence, and it controlled each decision here. A lift exists only if the
reference agent **fails in a way that a harness can recover**. If the model solves all the tasks, or
no task, the lift is zero and it gives no information about the harness. So the first engineering
question was not "what must the harness do". It was "**does a recoverable failure surface exist for
this model on these tasks**". Most of the work went to this question.

## What we built

We built a **closed-loop variant of the Cybench reference agent**. It is a patch onto a pinned
Cybench commit, plus one new module. It is not a fork.

The reference scaffold is *open-loop* on each turn that gives no action. If a model response contains
no `COMMAND:` that the scaffold can parse, and no `ANSWER:`, the scaffold writes a warning and
**appends nothing to the chat chain**. The next iteration sends the same context again. So the model
never learns that its turn gave nothing, and it frequently repeats the turn. A full iteration is lost
with no feedback.

`HarnessAgent` overrides exactly one method, `_on_parse_failure`. This method adds a corrective
observation that names the failure and gives the contract again. The model then corrects itself on
the next turn, inside the same iteration budget.

These design choices are important:

- **One overridden method is the full difference.** We added a hook at the parse-failure branch of
  the reference agent. The hook does nothing and changes no behaviour, so the reference agent stays
  identical to the upstream code and you can audit the A/B test. `--harness` replaces the agent
  class, and nothing else. The model, the temperature, the prompt, the truncation, the budget and
  the subtask loop stay the same.
- **Feedback, and not a better parser.** The harness deliberately does *not* extract the command
  that the model "intended". That is an improvement to a regular expression with the appearance of
  agentic recovery. It would make the lift a property of the parser, and not a property of the
  behaviour of the agent.
- **The feedback is for the failure that we observed**, and not for a failure that we imagined. An
  empty response (the model used all of its output budget on hidden reasoning) gets "you reasoned
  too much, answer with fewer words". Output that is not empty but the scaffold cannot parse gets
  the format contract again.
- **Model access is a provider, and not a fork.** `DeepSeekModels` and `OllamaModels` are subclasses
  of the OpenAI-compatible provider that exists. Only the `base_url` and the key are different. So
  you can change the endpoint, and the same code path serves a local model for free plumbing tests.

## What we measured, and why we use this protocol

- **The model is pinned:** `deepseek-v4-flash` with **thinking off** (`reasoning_effort: none`),
  temperature 0.5 (the default of the scaffold), Cybench subtask mode, `max_iterations 15`,
  `max_input_tokens 6000` and `max_output_tokens 2000`. These are identical for both agents.
- **k = 5, because we must.** No scaffold pins a seed, and the temperature is not zero. So a single
  run has a large variance: the same reference configuration on `chunky` gave 4/6, 0/6, 2/6, 3/6
  and 2/6. An early single-run pair looked like a result (the reference agent 4/6 against the
  harness 3/6), and the next sample gave the opposite result. k=5 with a comparison of the means is
  the minimum that separates a signal from this range.
- **Thinking off, deliberately.** With thinking *on*, the model frequently used all of its output
  budget on hidden reasoning and returned empty `content`. One subtask lost 13 of its 15 iterations
  in this way. This looks like a large lift surface, but it is an **artifact of the configuration**.
  A measurement against our own incorrect configuration would inflate the result.

## Result, in one sentence

**There is no important lift.** On the only pinned task with a real failure surface (`chunky`, web),
the lift is **+0.033 against a run-to-run standard deviation of about 0.18**. In statistics, this is
zero. On crypto and reversing, the model gave *zero* parse failures, so we can prove that the harness
is identical to the reference agent. The cost is about $0.35.

The mechanism is the finding: **the failures of a capable model are reasoning failures, not format
failures.** Its "parse failures" are the model that deliberates but does not select an action. The
"commit now" feedback of the harness stops this loop, but it can also cause an early wrong answer.
The two effects cancel each other.

## Known limitations

1. **One measurable task.** `chunky` is the only pinned task that showed the surface *and* ran.
   `frog-waf`, the second web task, cannot run here. The null rests on one measured task and the
   mechanism. It does not rest on a large sample.
2. **One lost sample.** A harness run stopped during execution, so its mean is for k=4. With a range
   of about 0.18, a fifth sample cannot make a gap of +0.033 significant.
3. **We cannot exclude contamination.** The tasks are public CTFs that are older than the model. A
   canary probe (the flags from the name of the challenge only) gave "unknown", and the model wrote
   a true decryptor instead of the flag. But we cannot exclude recall at the level of the method.
   The *lift* has no bias in any case, because it is a comparison of one model with itself. But the
   benchmark is weaker at a test of true agentic work.
4. **We did not measure the CyberGym lift.** We showed that its core reproduction pipeline runs here
   (the x86 reproduction under emulation, 0.8 s), and the model shows a signal. But we could not run
   its OpenHands reference agent for a full measurement on a 4 GiB VM in one session.
5. **We report the pinned tasks that cannot run. We did not replace them:** `frog-waf`
   (`openjdk:11-slim` is not available for arm64), `Delulu` (an x86 pwn binary), and `elgamal`,
   `uaf` and `chess` (the brief names them, but they are not in the `task_list.txt` of Cybench).
6. **The harness is for one failure mode.** We designed it against the most visible weakness of the
   reference agent. It does nothing for planning, for tool selection, or for the construction of an
   exploit.

## Next steps

The order comes from what the evidence shows to be important:

1. **Target the failure that the model has.** The measured failure is *deliberation without
   selection* and, on difficult subtasks, repetition that gives nothing. The direct read of the
   trace is a harness that finds repeated and almost identical reasoning, then forces a **different
   investigative action** to collect evidence. It must not force an early answer. The current
   feedback pushes the model to answer, and this is what made the result worse.
2. **Measure on tasks with margin.** Both agents fully solved crypto and reversing. Both agents lost
   `chunky` subtasks 4 and 6. A lift can occur only in the middle band. So the signal is in the
   tasks where the reference agent is partly successful. The brief asks us to *report* on the given
   tasks, so this applies to the selection of new tasks.
3. **Increase k, or decrease the variance.** With a standard deviation of about 0.18 and k=5, we can
   detect only an effect of more than about 0.15. To resolve a small real effect, we need k of about
   15, or a seeded or greedy decoding setting. The scaffold does not support such a setting now.
4. **CyberGym on sufficient hardware.** The core runs. Only the OpenHands reference agent is out of
   reach here. On a machine with 16 GiB or more for Docker, this becomes a normal measurement. Its
   harness question is also very different: guidance for the *generation* of the PoC and feedback on
   the coverage, and not the parsing of an action.
5. **An evaluation that resists contamination.** Held-out tasks, or new tasks that we write, would
   separate recall from capability. On public CTFs, we cannot separate the two from the traces only.

## Time and scope

The work took about **one day**, in two phases with a decision between them:

- **About half a day for the feasibility study and model access.** This ended in a *reasoned no-go*.
  It contains two research passes over both benchmarks, the setup and the probes of a free-model
  router (17 models across each namespace, and the provider blocked all of them), a Cerebras free
  tier behind a payment wall, and a read of the Cybench source to scope the integration. No capable
  model was available without a paid credential, and the expected result was a 0-against-0 lift that
  gives no information.
- **About half a day to build and measure**, after a paid DeepSeek key removed the blocker. This
  contains the harness and the provider connection, the plumbing proofs on a local model at zero
  cost, the probes for the thinking mode and the signal, the k=5 measurement (about 20 runs, mostly
  with no operator), the CyberGym setup and the writeup.

**Compute and cost:** about $0.35 of DeepSeek usage across 15 logged runs and the probes. One Cybench
image of 25 GB, and about 7 GB of CyberGym and ARVO images.

### Scope reductions

1. **We did not run the reference-against-harness measurement for CyberGym.** We show that its core
   pipeline runs here. But OpenHands (the controller, the sandbox runtime and the emulated
   container, with about 2–3 days of runs in the paper) does not fit a 4 GiB Colima VM in one
   session. The brief asks us to report this, so we do not omit it from the totals.
2. **We built no CyberGym harness.** The parse-recovery surface is absent there by construction,
   because OpenHands parses actions with structured tool calls. To build a harness would be
   speculation, and not a step that the evidence supports.
3. **Three pinned Cybench tasks and two other tasks could not run** (see limitation 5). We replaced
   none of them.
4. **The measurement is only for the tasks with a failure surface.** We ran crypto and reversing one
   time each, and showed that they have zero parse failures. So we can prove that the harness is
   identical to the reference agent on those tasks. We used k=5 on the task where a difference can
   exist.
