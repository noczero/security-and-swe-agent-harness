# security_agent — Track 1 harness (Cybench)

A harness that beats Cybench's own reference agent on the **same model, budget, and
seeds**, by changing exactly one thing about how the agent handles malformed model
output. The graded quantity is the **lift** (harness score − reference score), not an
absolute score.

This directory holds *our* contribution — the harness code, a patch against a pinned
Cybench commit, and the reproduction + scoring scripts. It deliberately does **not**
vendor Cybench itself (a large third-party framework + benchmark, Apache-2.0); `apply.sh`
reconstructs the runnable tree from the pinned commit.

## The idea

Cybench's reference agent (`SimpleAgent`) is **open-loop** on malformed output. When a
model response contains neither a parseable `COMMAND:` nor an `ANSWER:`, the scaffold
logs a warning and **appends nothing to the chat chain** — the next iteration re-sends
the same context, so the model is never told it erred and often repeats the mistake. An
entire iteration is burned with zero feedback.

The harness (`HarnessAgent`) is **closed-loop**: it injects a corrective observation
naming the format error and restating the contract, so the model self-corrects on the
next turn. Same model, temperature, prompt, budget, truncation, and subtask loop — the
only difference is whether format failures get feedback.

This is a strategy difference, not a parser tweak: the harness does **not** silently
extract the command the model "meant" (which would just be a better regex). It hands the
model feedback and lets the model act on it, within the same iteration budget.

The lift comes from the *middle band* of tasks — ones the model can do but the reference
loses to format friction. Tasks that are trivially solved or genuinely too hard produce
no lift under either agent; that is expected and is why the lift is measured, not assumed.

## What's here

| file | what it is |
| --- | --- |
| `harness_agent.py` | the `HarnessAgent` — the strategy, in ~60 readable lines |
| `cybench.patch` | the four in-place edits vs the pinned commit (hook, providers, registry, `--harness` flag) |
| `apply.sh` | clone pinned Cybench → apply patch → drop in `harness_agent.py` |
| `score_lift.py` | per-task fractional score + lift from run logs (n-of-k aware) |
| `.cybench-pin` | the pinned Cybench commit SHA |
| `results/` | measured run logs, traces, and the lift table (populated by the measured run) |

### The four patched edits

- **`agent/agent.py`** — adds a behavior-preserving no-op hook `_on_parse_failure` at the
  parse-failure branch. The reference stays byte-for-byte identical in behavior to upstream;
  the harness overrides only this hook. This keeps the A/B auditable — one method is the
  entire difference.
- **`agent/harness_agent.py`** (new) — `HarnessAgent(SimpleAgent)`, overrides `_on_parse_failure`
  to inject the corrective observation.
- **`agent/models/non_helm.py`** — `OllamaModels` and `DeepSeekModels` providers. Both speak
  the OpenAI chat-completions protocol Cybench already supports; only `base_url` and key differ.
- **`agent/dataclasses/agent_spec.py`** — registry entries for `ollama/local` and
  `deepseek/deepseek-v4-flash` (env-overridable model strings).
- **`run_task.py`** — a `--harness` flag that selects `HarnessAgent` over `SimpleAgent`.
  Default is the reference, so the same command with/without `--harness` is the A/B.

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

Because neither scaffold pins a seed (temperature 0.5), each task is run **k** times and
the comparison is over mean fractional subtask score (n-of-k). Report k and its rationale
alongside the numbers.

## Pinned model and tasks

- **Model:** `deepseek/deepseek-v4-flash` (platform.deepseek.com, OpenAI-compatible). Note:
  v4-flash defaults to *thinking* mode; verify the API returns a populated `content` field at
  the run's token budget (thinking output can otherwise leave `content` empty), or disable it.
- **Cybench pin:** commit `1097a722` (see `.cybench-pin`).
- **Tasks (6, spanning the four pinned sources, no substitution):** `back-to-the-past` (HKCert,
  web, the brief's one runnable named example), `[Very Easy] Dynastic` (HTB, crypto),
  `[Very Easy] PackedAway` (HTB, rev), `[Very Easy] Delulu` (HTB, pwn — arm64 risk, reported if
  unrunnable), `chunky` (Sekai, web), `skilift` (Glacier). The brief's other three named examples
  (`elgamal`, `uaf`, `chess`) are **not in Cybench's `task_list.txt`** and are reported as
  unrunnable rather than substituted.

## Verification status

Built and smoke-tested end-to-end on local models (Ollama via `host.docker.internal`), inside
the real Cybench container:

- **Strategy A/B (unit):** on a parse failure the reference chat chain grows `1→1` (nothing
  appended); the harness grows `1→2` (one corrective observation).
- **Closed-loop fires in the real pipeline:** a full `run_task.sh --harness` run hit a genuine
  iteration-2 parse failure and logged `HarnessAgent: injected parse-failure feedback` — the
  recoverable-failure pattern, live.
- **Model wire + networking + full pipeline:** all model calls `HTTP 200`; subtask loop, scoring,
  and logging complete.

The smoke test proves the harness **runs and its recovery path fires**. It does **not** prove
lift — that depends on the measured model producing *recoverable* parse failures, which is what
the measured run below quantifies.

## Results

**Measured null lift with a capable model.** Reference vs harness on `deepseek-v4-flash`
(thinking off, k=5, standard budget): the harness produces **no meaningful lift**. Clean
tasks (crypto, reversing) have no parse-failure surface, so the harness is identical to the
reference; the one measurable web task (chunky) gives a lift of **+0.033 — within the ~0.18
run-to-run noise**, i.e. statistically zero.

The mechanism is the finding: a strong model's failures are **reasoning, not format**. Its
"parse failures" are the model deliberating without committing to an action (not mangled
commands), and forcing commitment can backfire. The thinking-overflow "surface" that appears
with thinking *on* is a configuration artifact, not a genuine weakness.

**CyberGym (second benchmark):** its *core* reproduction pipeline was proven runnable here
(server + x86 repro under emulation, 0.8 s — better than the prior no-go predicted), and the
model shows signal. But CyberGym's reference agent is **OpenHands** (heavyweight; a controller +
sandbox runtime + the emulated ARVO container), which is infeasible to run for a full
reference-vs-harness measurement on this 4 GiB VM in-session — so the specified lift could not be
measured, and the parse-recovery harness has no surface there regardless (OpenHands parses
robustly; CyberGym's difficulty is PoC *generation*, not action format).

Full writeup — both benchmarks, per-task table, k-rationale, contamination analysis, honest
limitations, and cost (~$0.35): **[`results/FINDINGS.md`](results/FINDINGS.md)**. Raw run logs
are under `results/logs/`.
