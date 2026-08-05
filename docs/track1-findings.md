# Track 1 — tried, opened again, and measured

The history of Track 1 is a decision trail. It is important to state it plainly, because the
conclusion changed when the constraints changed. The true record is more useful than a clean one.

## First pass — recorded as a reasoned no-go

We started Track 1 late, after Track 2 and Track 3. Cybench ran correctly on the machine. But each
capable model that needs no credentials was geoblocked, behind a payment wall, or too weak. The scope
of the work did not permit a personal hosted-API key. Without access to a capable model, the most
probable result was a 0-against-0 lift, which gives no information. So we recorded Track 1 as a
no-go. We did not make a hollow number.

## Opened again — a paid model, and the measurement

We then paid for a **DeepSeek-v4-flash** key, and this removed the blocker. We did Track 1 from end
to end:

- A closed-loop parse-recovery **harness**, built as a patch onto the pinned Cybench
  (`security_agent_harness/`).
- A **measurement of the reference agent against the harness** (k=5, thinking off, the budget from
  the paper).

We also set up the core reproduction pipeline of CyberGym, and **showed that it runs here** (the x86
reproduction under emulation, 0.8 s). This is better than the earlier feasibility research predicted.

## Result — a measured null lift

The harness gives **no important lift** with a capable model (Cybench chunky, k=5: **+0.033**, inside
about 0.18 of run-to-run noise). The mechanism is the finding. The failures of a strong model are
**reasoning failures, not format failures**. Its "parse failures" are the model that deliberates but
does not select an action. They are not incorrect commands. If the harness forces the model to
select, the result can be worse. The thinking-overflow "surface" that occurs with thinking on is an
artifact of the configuration. The core of CyberGym runs and shows a signal. But its OpenHands
reference agent makes the specified measurement impossible on this 4 GiB VM in one session, and the
parse-recovery harness has no surface there in any case.

The canonical Track 1 report gives the full measured writeup: the table for each task, the mechanism,
the **contamination analysis**, CyberGym, the reason for the k value, the honest limitations and the
cost (about $0.35).

**→ [`security_agent_harness/results/FINDINGS.md`](../security_agent_harness/results/FINDINGS.md)**

This is the Track 1 risk, and we now measured it. A capable model with a correct configuration leaves
no recoverable-failure surface for the harness. The harness is real, and we verified it. But it has
nothing to recover. We report this because the brief prefers transparency and judgment to an inflated
number.
