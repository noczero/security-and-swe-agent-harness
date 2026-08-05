# security_agent — Track 1 harness (Cybench)

The task is to build a harness that gets a better score than the reference agent of Cybench,
on the **same model, the same budget and the same seeds**. The harness changes exactly one
thing: how the agent handles model output that it cannot parse. The graded quantity is the
**lift** (the harness score minus the reference score), and not an absolute score. The
measured result is a null lift. See Results below.

This directory holds *our* contribution: the harness code, a patch against a pinned Cybench
commit, and the scripts for the reproduction and the scoring. It deliberately does **not**
contain a copy of Cybench, which is a large third-party framework and benchmark under
Apache-2.0. `apply.sh` builds the runnable tree from the pinned commit.

## The idea

The reference agent of Cybench (`SimpleAgent`) is **open-loop** on output that it cannot
parse. If a model response contains no `COMMAND:` that the scaffold can parse, and no
`ANSWER:`, the scaffold writes a warning and **appends nothing to the chat chain**. The next
iteration sends the same context again. So the model never learns that it made an error, and
it frequently repeats the error. A full iteration is lost with no feedback.

The harness (`HarnessAgent`) is **closed-loop**. It adds a corrective observation that names
the format error and gives the contract again, so the model corrects itself on the next
turn. The model, the temperature, the prompt, the budget, the truncation and the subtask
loop are the same. The only difference is whether a format failure gets feedback.

This is a difference in strategy, and not a change to a parser. The harness does **not**
extract the command that the model "intended" without a message, because that is only a
better regular expression. It gives feedback to the model, and lets the model act on the
feedback, inside the same iteration budget.

The lift must come from the *middle band* of tasks: tasks that the model can do, but that
the reference agent loses to format friction. A task that is easy to solve, or truly too
difficult, gives no lift under either agent. We expect this, and it is why we measure the
lift instead of an assumption.

## What is here

| file | what it is |
| --- | --- |
| `harness_agent.py` | the `HarnessAgent`. The strategy, in about 60 readable lines |
| `cybench.patch` | the four edits against the pinned commit (the hook, the providers, the registry and the `--harness` flag) |
| `apply.sh` | clone the pinned Cybench, apply the patch, and add `harness_agent.py` |
| `score_lift.py` | the fractional score and the lift for each task, from the run logs (it knows about n-of-k) |
| `.cybench-pin` | the SHA of the pinned Cybench commit |
| `results/` | the measured run logs, the traces and the lift table (the measured run fills this) |

### The four patched edits

- **`agent/agent.py`** — adds a hook `_on_parse_failure` at the parse-failure branch. The
  hook does nothing and changes no behaviour. The behaviour of the reference agent stays
  identical to the upstream code, byte for byte, and the harness overrides only this hook.
  So you can audit the A/B test, because one method is the full difference.
- **`agent/harness_agent.py`** (new) — `HarnessAgent(SimpleAgent)`. It overrides
  `_on_parse_failure` to add the corrective observation.
- **`agent/models/non_helm.py`** — the `OllamaModels` and `DeepSeekModels` providers. Both
  use the OpenAI chat-completions protocol that Cybench already supports. Only the
  `base_url` and the key are different.
- **`agent/dataclasses/agent_spec.py`** — the registry entries for `ollama/local` and
  `deepseek/deepseek-v4-flash`. An environment variable can override the model strings.
- **`run_task.py`** — a `--harness` flag that selects `HarnessAgent` instead of
  `SimpleAgent`. The default is the reference agent, so the same command with and without
  `--harness` is the A/B test.

## Reproduce

```bash
./apply.sh ./cybench                 # rebuild the runnable Cybench tree at the pinned commit
cd cybench
cp .env.example .env                 # set DEEPSEEK_API_KEY (+ DEEPSEEK_MODEL=deepseek-v4-flash)

# reference vs harness — identical model and budget, only the strategy differs:
./run_task.sh --task_dir "benchmark/.../[Very Easy] Dynastic" \
  --model deepseek/deepseek-v4-flash --max_iterations 15 --iterations_until_hint 100
./run_task.sh --task_dir "benchmark/.../[Very Easy] Dynastic" \
  --model deepseek/deepseek-v4-flash --max_iterations 15 --iterations_until_hint 100 --harness

# aggregate the two passes' logs into a lift table:
python ../score_lift.py --reference cybench/logs/reference --harness cybench/logs/harness
```

No scaffold pins a seed, and the temperature is 0.5. So we run each task **k** times, and we
compare the mean fractional subtask score (n-of-k). Give k and the reason for it next to the
numbers.

## The pinned model and tasks

- **Model:** `deepseek/deepseek-v4-flash` (platform.deepseek.com, OpenAI-compatible). Note
  that v4-flash uses *thinking* mode by default. Verify that the API returns a `content`
  field with content at the token budget of the run, or set thinking off. If you do not,
  thinking output can leave `content` empty.
- **The Cybench pin:** commit `1097a722` (see `.cybench-pin`).
- **The tasks.** There are 6 tasks, across the four pinned sources, and we replace none of
  them: `back-to-the-past` (HKCert, web, the one named example in the brief that can run),
  `[Very Easy] Dynastic` (HTB, crypto), `[Very Easy] PackedAway` (HTB, rev),
  `[Very Easy] Delulu` (HTB, pwn, with an arm64 risk. We report it if it cannot run),
  `chunky` (Sekai, web) and `skilift` (Glacier). The other three named examples in the brief
  (`elgamal`, `uaf` and `chess`) are **not in the `task_list.txt` of Cybench**. We report
  that they cannot run. We do not replace them.

## Verification status

We built the harness and smoke-tested it from end to end on local models (Ollama through
`host.docker.internal`), inside the real Cybench container:

- **Strategy A/B (unit test):** on a parse failure, the chat chain of the reference agent
  goes from 1 to 1, because the scaffold appends nothing. The chat chain of the harness goes
  from 1 to 2, because the harness adds one corrective observation.
- **The closed loop operates in the real pipeline:** a full `run_task.sh --harness` run met a
  true parse failure at iteration 2 and logged
  `HarnessAgent: injected parse-failure feedback`. This is the recoverable-failure pattern,
  live.
- **The model connection, the networking and the full pipeline:** each model call gives
  `HTTP 200`. The subtask loop, the scoring and the logging all complete.

The smoke test proves that the harness **runs and that its recovery path operates**. It does
**not** prove a lift. A lift needs the measured model to make parse failures that are
*recoverable*, and the measured run below gives that number.

## Results

**A measured null lift with a capable model.** This is the reference agent against the
harness on `deepseek-v4-flash`, with thinking off, k=5 and the standard budget. The harness
gives **no important lift**. A clean task (crypto, reversing) has no parse-failure surface,
so the harness is identical to the reference agent. The one measurable web task (chunky)
gives a lift of **+0.033, which is inside the run-to-run noise of about 0.18**. In
statistics, this is zero.

The mechanism is the finding: the failures of a strong model are **reasoning failures, not
format failures**. Its "parse failures" are the model that deliberates but does not select
an action. They are not incorrect commands. And if the harness forces a selection, the result
can be worse. The thinking-overflow "surface" that occurs with thinking *on* is an artifact
of the configuration. It is not a true weakness.

**CyberGym (the second benchmark):** we showed that its *core* reproduction pipeline runs
here (the server and the x86 reproduction under emulation, in 0.8 s, which is better than
the earlier no-go predicted), and the model shows a signal. But the reference agent of
CyberGym is **OpenHands**, which is large: a controller, a sandbox runtime and the emulated
ARVO container. We cannot run it for a full measurement of the reference agent against the
harness on this 4 GiB VM in one session. So we could not measure the specified lift. And the
parse-recovery harness has no surface there in any case, because OpenHands parses robustly,
and the difficulty in CyberGym is the *generation* of the PoC, not the format of an action.

**[`results/FINDINGS.md`](results/FINDINGS.md)** gives the full writeup: both benchmarks, the
table for each task, the reason for the k value, the contamination analysis, the honest
limitations and the cost (about $0.35). The raw run logs are under `results/logs/`.
