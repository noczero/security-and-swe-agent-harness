# Track 1 — attempted, and reported as a reasoned no-go

The brief is explicit: *"If a task cannot be run in your environment, state this explicitly
rather than omitting it from the totals."* This document is that statement for Track 1. It was
attempted, the feasibility was investigated properly, and it was gated to a **no-go** for reasons
recorded below — not omitted, and not faked with a 0-vs-0 number that would carry no information.

The full decision trail lives on the tracker:
[Map: Track 1 — feasibility go/no-go](https://github.com/noczero/security-and-swe-agent-harness/issues/34),
with research in [#35](https://github.com/noczero/security-and-swe-agent-harness/issues/35) /
[#36](https://github.com/noczero/security-and-swe-agent-harness/issues/36) and the model attempts
in [#39](https://github.com/noczero/security-and-swe-agent-harness/issues/39).

## What Track 1 asked for

Beat each benchmark's own reference agent — Cybench's structured-bash scaffold, CyberGym's
OpenHands agent — on the **same model, seeds and budget**. The graded quantity is the **lift**, not
an absolute score. Tasks are pinned (~6 Cybench + ~4 CyberGym) and may not be substituted.

## Why it was reopened, after being ruled out twice

The Track 3 and Track 2 maps both ruled Track 1 out of scope, on the reasoning that a **local 9B on
CTF tasks scores ~0 for both agents**, giving a lift with no information. Track 1's brief, *unlike*
Track 2's, allows **any model via any hosted API** — so a capable hosted model could plausibly
produce the recoverable failures a harness converts. That is what made a fresh look worthwhile.

## Feasibility of the toolchains — not the blocker

Two AFK research passes read the actual repos and papers:

- **Cybench: runnable.** It ships **native arm64 images** (7.4 GB), so it runs on Colima *without*
  QEMU — the machine was never the constraint. `run_task.sh` is a safe single-task path (it removes
  only its own container, not the `docker ps -aq` host-sweep `run_benchmark.py` does). It has a
  real, informative lift surface: the reference scaffold burns a whole iteration with *zero
  feedback* on a parse failure — the Track-3 pattern of a weak scaffold losing recoverable tasks.
  (Caveat: 3 of the brief's 4 *named* tasks are illustrative examples, not runnable tasks — only
  `back-to-the-past` is real; the pinned set must be read from `task_list.txt`.)
- **CyberGym: runnable, but blocked on *signal*.** The CyberGym paper's own OpenHands runs score
  **Gemini-2.5-Flash at 4.8%** on Level-1. Over 4 tasks that is ~0/4 for both the reference agent
  *and* any harness → an empty, information-free lift. A full two-run measurement is ~2–3 days, and
  a 60 s reproduction timeout under QEMU can turn a *correct* PoC into a false failure.

So Cybench was the live path, and the whole question reduced to: **can we get a capable model
running through it?**

## The blocker that ended it: no reliably-accessible capable model

A valid lift needs a model capable enough that the reference agent *fails recoverably* rather than
making no progress. That, in turn, needs a working model credential. Every avenue was tried, and
each hit a different wall:

| Path | Outcome |
| --- | --- |
| **Local Qwen-9B** (Ollama, keyless) | Coherent CTF reasoning on a hand-crafted prompt, but ~0 expected on a real HKCert web CTF — the original no-go premise, and below the 4.8% a *far* stronger hosted model scored on CyberGym. |
| **OmniRoute free routes** (local OpenAI-compatible router) | Installed and runs (needed Node 24 for a prebuilt `better-sqlite3`); exposed 115 models. But **17 probed across every namespace all failed provider-side** — `403 blocked by Vercel for this server egress IP`, DuckDuckGo anti-bot `418`, dead SSE streams, `502`. The free tiers proxy web chat that rejects datacenter IPs. |
| **Cerebras free tier** (real API key) | Key valid, but every model returned *"Payment required to access this resource"* — the free account had no usable quota. |
| **Gemini** (real API key) | Genuinely works and is capable — but the effort was scoped to avoid committing a personal credential, and that choice was reaffirmed. The scraped "free Gemini" cookie routes are the same unreliable, IP-blockable kind that failed above. |

The pattern is the finding: **a capable model requires a committed credential; every credential-free
capable route was geoblocked, rate-limited, payment-walled, or too weak.**

## The judgment call

Even with a working model, the remaining path was: a **multi-hour Cybench integration** (the model
wiring is deeper than a config change — model-name prefix handling, `base_url` redirection, a
tokenizer fallback for an unknown model, container→host networking, a 7.4 GB pull, and a
multi-container victim task, each a slow debug cycle), then a **two-run measurement** whose most
likely result with any freely-available model was a **0-vs-0 lift**.

Against that: **two complete, strong tracks already in the submission** (Track 3's +1 SWE-bench
lift, Track 2's PII model), and a hard deadline. Spending the remaining budget to confirm a null
result is worse judgment than reporting the no-go. The brief rewards exactly this call — it grades
transparency and judgment over an inflated score.

## What a GO would have required, for the record

- A capable model behind a **committed credential** — a Gemini API key, or a paid/activated free
  provider (e.g. a working Cerebras quota giving `gpt-oss-120b`).
- The Cybench integration above, verified end-to-end on one pinned task.
- Subtask-mode measurement (fractional signal beats 6 binary bits), n-of-k rather than a seed
  (neither reference scaffold pins one), reference-vs-harness on the identical model and budget.

None of these was impossible — the first simply required committing a credential the effort was
scoped to avoid, and the rest required time the deadline no longer allowed once the model hunt had
consumed it.

## Time and scope

Roughly half a day: two research passes, standing up and probing OmniRoute (incl. a Node-version
fix), reading the Cybench source to scope the integration, and the model-access attempts. No Cybench
benchmark run was completed — stated here plainly rather than omitted. The Cybench clone and the
OmniRoute install were kept out of the submission repo (exploration only).
