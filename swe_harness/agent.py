"""The harness agent.

Subclasses mini-swe-agent's own benchmark agent so the model, container and
runner plumbing are byte-identical to the baseline; the only thing that differs
between the two runs is the scaffolding added here.

Budget note: mini-swe-agent enforces `step_limit` against `n_calls`, which is
incremented only in `query()`. Commands this harness runs itself go straight to
`env.execute` and so cost no LLM calls — which is exactly the agreed parity
definition (budget = LLM calls) rather than a special case bolted on.
"""

from __future__ import annotations

import re

from minisweagent.run.benchmarks.utils.common import ProgressTrackingAgent

# How many consecutive identical commands before the harness intervenes. The
# captured baseline issued one identical command 24 times; 3 catches a loop early
# while leaving room for a legitimate retry after an edit.
LOOP_THRESHOLD = 3

# LLM calls held back so the harness can still verify and submit after the agent
# has had its turn. The captured baseline spent every step and submitted nothing.
SUBMIT_RESERVE = 2

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# Present in the probe command so tests can recognise it, and so the probe is
# greppable in a trajectory when auditing what the harness did.
SYNTAX_PROBE_MARKER = "__mswea_harness_syntax_probe__"

# Asks git which files the agent actually changed, then parses those. Keying off
# observed file state rather than the command text means breakage is caught no
# matter how the edit was made — sed, heredoc, redirect or editor.
SYNTAX_PROBE_COMMAND = """python3 -c '
import ast, subprocess  # __MARKER__
try:
    changed = subprocess.run(["git", "diff", "--name-only"], capture_output=True, text=True, timeout=20).stdout.split()
except Exception:
    changed = []
for path in changed:
    if not path.endswith(".py"):
        continue
    try:
        ast.parse(open(path).read())
    except SyntaxError as exc:
        print(path + ":" + str(exc.lineno) + ": " + str(exc.msg))
    except OSError:
        pass
' 2>/dev/null""".replace("__MARKER__", SYNTAX_PROBE_MARKER)


class HarnessAgent(ProgressTrackingAgent):
    """Reference-agent behaviour plus scaffolding that recovers lost tasks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._syntax_broken = False
        self._last_command: str | None = None
        self._repeat_count = 0

    # --- loop detection ----------------------------------------------------

    @staticmethod
    def _normalise(command: str) -> str:
        """Collapse whitespace so cosmetically different repeats still match."""
        return re.sub(r"\s+", " ", command).strip()

    def _check_for_loop(self, actions: list[dict]) -> None:
        commands = [self._normalise(a.get("command", "")) for a in actions if a.get("command")]
        if not commands:
            return
        command = commands[-1]

        if command == self._last_command:
            self._repeat_count += 1
        else:
            self._last_command, self._repeat_count = command, 1
            return

        if self._repeat_count < LOOP_THRESHOLD:
            return

        # Reset so the agent gets a fresh allowance rather than an interruption
        # on every subsequent step.
        self._repeat_count = 0
        excerpt = command if len(command) <= 200 else command[:200] + " ..."
        self.add_messages(
            self.model.format_message(
                role="user",
                content=(
                    "<harness_intervention>\n"
                    f"You have now run this same command {LOOP_THRESHOLD} times and it has not "
                    "moved you forward:\n\n"
                    f"    {excerpt}\n\n"
                    "Do not run it again. The repetition means your current theory is wrong, "
                    "not that the command needs another attempt. Change approach: re-read the "
                    "error text, inspect the file you last changed, or try a different part of "
                    "the problem.\n"
                    "</harness_intervention>"
                ),
                extra={"harness_intervention": "loop_detected"},
            )
        )

    # --- syntax validation -------------------------------------------------

    def _probe_syntax(self) -> str:
        """Return parse errors in files the agent has changed, or "" if clean."""
        try:
            result = self.env.execute({"command": SYNTAX_PROBE_COMMAND})
        except Exception:
            # A probe must never be able to fail a run it was only observing.
            return ""
        return (result.get("output") or "").strip()

    def _validate_syntax(self) -> None:
        problems = self._probe_syntax()
        if problems:
            self._syntax_broken = True
            self.add_messages(
                self.model.format_message(
                    role="user",
                    content=(
                        "<harness_validation>\n"
                        "Your last edit left a file that no longer parses. Until this is "
                        "fixed every test will fail for reasons unrelated to the task, so "
                        "repair the syntax before running anything else.\n\n"
                        f"{problems}\n"
                        "</harness_validation>"
                    ),
                    extra={"harness_intervention": "syntax_broken"},
                )
            )
        elif self._syntax_broken:
            self._syntax_broken = False
            self.add_messages(
                self.model.format_message(
                    role="user",
                    content=(
                        "<harness_validation>\nThe file parses again. Continue with the task.\n"
                        "</harness_validation>"
                    ),
                    extra={"harness_intervention": "syntax_recovered"},
                )
            )

    # --- verifier-gated submission -----------------------------------------

    def _budget_nearly_spent(self) -> bool:
        limit = self.config.step_limit
        return limit > 0 and self.n_calls >= max(1, limit - SUBMIT_RESERVE)

    def _gate_submission(self) -> None:
        """Verify, then submit, rather than trusting the agent to remember.

        Deliberately blind to the benchmark's own FAIL_TO_PASS tests: consulting
        them would leak the evaluation into the agent. Validation here is that a
        patch exists and that what it produced still parses.
        """
        diff = (self.env.execute({"command": "git diff"}).get("output") or "").strip()

        if not diff:
            self.add_messages(
                self.model.format_message(
                    role="user",
                    content=(
                        "<harness_intervention>\n"
                        "You are nearly out of budget and `git diff` shows **no changes** to "
                        "tracked files, so there is nothing to submit and this task will score "
                        "zero. Stop investigating and edit the source file you believe is at "
                        "fault now.\n"
                        "</harness_intervention>"
                    ),
                    extra={"harness_intervention": "no_changes_to_submit"},
                )
            )
            return

        if problems := self._probe_syntax():
            self.add_messages(
                self.model.format_message(
                    role="user",
                    content=(
                        "<harness_intervention>\n"
                        "You have changes, but the harness will not submit them because the "
                        "result does not parse. Fix this now or the work is lost:\n\n"
                        f"{problems}\n"
                        "</harness_intervention>"
                    ),
                    extra={"harness_intervention": "unparseable_patch"},
                )
            )
            return

        # Raises Submitted from the environment, which ends the run.
        self.env.execute({"command": f"echo {SUBMIT_MARKER} && git diff"})

    def step(self) -> list[dict]:
        if self._budget_nearly_spent():
            self._gate_submission()
        return super().step()

    def execute_actions(self, message: dict) -> list[dict]:
        observations = super().execute_actions(message)
        actions = message.get("extra", {}).get("actions") or []
        if actions:
            self._validate_syntax()
            self._check_for_loop(actions)
        return observations
