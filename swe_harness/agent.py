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

from minisweagent.run.benchmarks.utils.common import ProgressTrackingAgent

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

    def execute_actions(self, message: dict) -> list[dict]:
        observations = super().execute_actions(message)
        if message.get("extra", {}).get("actions"):
            self._validate_syntax()
        return observations
