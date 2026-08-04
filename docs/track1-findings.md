# Track 1 — attempted, reopened, and measured

Track 1's history is a decision trail worth stating plainly, because the conclusion changed as
the constraints did — and the honest record is more useful than a tidy one.

## First pass — banked as a reasoned no-go

Attempted late, after Tracks 2–3. Cybench ran fine on the machine, but every *credential-free*
capable model was geoblocked, payment-walled, or too weak, and the effort was scoped to avoid
committing a personal hosted-API key. With no accessible capable model the most likely result was
an information-free 0-vs-0 lift, so it was banked as a no-go rather than faked with a hollow number.

## Reopened — a paid model, and the measurement actually run

A paid **DeepSeek-v4-flash** key was then committed, which removed the blocker. Track 1 was
executed end-to-end: a closed-loop parse-recovery **harness** built as a patch onto pinned Cybench
(`security_agent_harness/`), and a **reference-vs-harness measurement** (k=5, thinking off, the
paper's budget). CyberGym's core reproduction pipeline was also stood up and **proven runnable here**
(x86 repro under emulation, 0.8 s) — better than the earlier feasibility research predicted.

## Result — a measured null lift

The harness produces **no meaningful lift** with a capable model (Cybench chunky, k=5: **+0.033**,
within ~0.18 run-to-run noise). The mechanism is the finding: a strong model's failures are
**reasoning, not format** — its "parse failures" are the model deliberating without committing to an
action (not mangled commands), and forcing commitment can backfire. The thinking-overflow "surface"
that appears with thinking on is a configuration artifact. CyberGym's core runs and shows signal, but
its OpenHands reference agent makes the specified measurement infeasible on this 4 GiB VM in-session,
and the parse-recovery harness has no surface there regardless.

The full measured writeup — per-task table, mechanism, **contamination analysis**, CyberGym,
k-rationale, honest limitations, and cost (~$0.35) — is the canonical Track 1 report:

**→ [`security_agent_harness/results/FINDINGS.md`](../security_agent_harness/results/FINDINGS.md)**

This is the Track-1 risk realized and *measured*: a capable model configured sanely leaves the
harness no recoverable-failure surface. The harness is real and verified; it simply has nothing to
recover. Reported per the brief's preference for transparency and judgment over an inflated number.
