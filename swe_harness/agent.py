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

import base64
import inspect

from minisweagent.exceptions import InterruptAgentFlow
from minisweagent.run.benchmarks.utils.common import ProgressTrackingAgent

from swe_harness import replace_tool
from swe_harness.util import collapse_whitespace

REPLACE_TOOL_PATH = "/usr/local/bin/hreplace"

# How many consecutive identical commands before the harness intervenes. The
# captured baseline issued one identical command 24 times; 3 catches a loop early
# while leaving room for a legitimate retry after an edit.
LOOP_THRESHOLD = 3

# LLM calls held back so the harness can still verify and submit after the agent
# has had its turn. The captured baseline spent every step and submitted nothing.
SUBMIT_RESERVE = 2

# Fraction of the budget after which "you have edited nothing" is worth saying.
# The end-of-budget gate fires with SUBMIT_RESERVE calls left, which is far too
# late to act on: 7 of 8 baseline instances never submitted at all, and a warning
# two calls from the end cannot change that.
EARLY_WARNING_AT = 0.5

# The reference agent gives up after 3 consecutive format errors, which killed a
# harness instance at 29 of 40 calls with 11 unspent. Recovering from the model's
# own malformed output is scaffolding, so the harness is more patient.
MAX_FORMAT_ERRORS = 8

# A malformed tool call surfaces as a provider exception and killed a baseline
# instance outright at 10 of 40 calls. Retrying is worth a couple of calls, and
# each retry is charged to the budget like any other model call.
QUERY_RETRIES = 2

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# Present in the probe command so tests can recognise it, and so the probe is
# greppable in a trajectory when auditing what the harness did.
SYNTAX_PROBE_MARKER = "__mswea_harness_syntax_probe__"
REPRO_PROBE_MARKER = "__mswea_harness_repro_probe__"

# Every probe prints this on completion. Its ABSENCE means the probe itself
# failed rather than found nothing - a distinction that cost two components:
# both ran subprocess with capture_output=, which is Python 3.7+, while the
# testbeds pin 3.6. They failed silently in every run and looked like "clean".
PROBE_OK = "__PROBE_OK__"

# Context engineering. Measured on the first harness run: every hreplace failure
# happened 7k-15.5k tokens after the tool contract was shown (median ~13k), and
# by the end of a run the submit protocol sits ~25k tokens back - which is where
# 7 of 8 agents lost it. Both are lost-in-the-middle, so the fix is to restate
# the contract at the point of need rather than to reword it at the start.
ANCHOR_EVERY = 10
MAX_CONTRACT_REMINDERS = 2

# One source for the replace-tool contract, used both when announcing it and when
# restating it after a malformed call, so the two cannot drift apart.
# Two parts, not three. Measured: the model omitted the opening marker in every
# partial-marker failure, writing the old text first and marking only the
# transition. Teaching that shape matches how it already behaves; the fuller
# three-marker form is still accepted.
REPLACE_TOOL_CONTRACT = (
    "hreplace path/to/file.py <<'HEOF'\n"
    "        the exact existing lines, with their real indentation\n"
    "<<<NEW\n"
    "        the replacement lines, with their real indentation\n"
    "HEOF"
)

# Asks git which files the agent actually touched, then parses those. Keying off
# observed file state rather than the command text means breakage is caught no
# matter how the edit was made — sed, heredoc, redirect or editor.
# `git status --porcelain` rather than `git diff --name-only`: the latter lists
# only tracked modifications, so a newly created file that does not parse would
# go unnoticed.
SYNTAX_PROBE_COMMAND = """python3 -c '
import ast, subprocess  # __MARKER__
try:
    p = subprocess.Popen(["git", "status", "--porcelain"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = p.communicate(timeout=20)[0].decode("utf-8", "replace")
    changed = [line[3:].strip() for line in out.splitlines() if len(line) > 3]
except Exception as exc:
    print("PROBE_ERROR " + str(exc))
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
print("__PROBE_OK__")
'""".replace("__MARKER__", SYNTAX_PROBE_MARKER)


# Runs the agent's OWN reproduction scripts before submitting. Deliberately not
# the benchmark's FAIL_TO_PASS tests, which would leak the evaluation; these are
# untracked files the agent wrote itself, and across the measured runs the agents
# created 34 distinct ones. Bounded to 3 scripts and 60s each so a hung or
# chatty script cannot eat the run.
REPRO_PROBE_COMMAND = """python3 -c '
import subprocess  # __MARKER__
try:
    p = subprocess.Popen(["git", "status", "--porcelain"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = p.communicate(timeout=20)[0].decode("utf-8", "replace")
except Exception as exc:
    print("PROBE_ERROR " + str(exc))
    out = ""
scripts = []
for line in out.splitlines():
    if not line.startswith("??"):
        continue
    path = line[3:].strip()
    if path.endswith(".py") and ("test" in path.lower() or "repro" in path.lower()):
        scripts.append(path)
for path in scripts[:3]:
    try:
        proc = subprocess.Popen(["python3", path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        combined = proc.communicate(timeout=60)[0].decode("utf-8", "replace")
    except Exception:
        continue
    if proc.returncode != 0:
        print("FAILED: " + path)
        print(combined.strip()[-600:])
print("__PROBE_OK__")
'""".replace("__MARKER__", REPRO_PROBE_MARKER)


class HarnessAgent(ProgressTrackingAgent):
    """Reference-agent behaviour plus scaffolding that recovers lost tasks."""

    def __init__(self, *args, **kwargs):
        # More patience with the model's own malformed output than the reference
        # agent's default of 3; overridable from config.
        kwargs.setdefault("max_consecutive_format_errors", MAX_FORMAT_ERRORS)
        super().__init__(*args, **kwargs)
        self._syntax_broken = False
        self._last_command: str | None = None
        self._repeat_count = 0
        self._replace_tool_installed = False
        self._warned_no_changes = False
        self._first_warning_call: int | None = None
        self._warned_repro_failing = False
        self._repro_checked = False
        self._broken_probes: set[str] = set()
        self._contract_reminders = 0
        self._last_anchor = 0

    def _intervene(self, tag: str, body: str) -> None:
        """Say something to the agent, tagged so the trajectory records why.

        Every harness intervention goes through here, so all of them are
        auditable by filtering the trajectory on `harness_intervention`.
        """
        self.add_messages(
            self.model.format_message(role="user", content=body, extra={"harness_intervention": tag})
        )

    # --- loop detection ----------------------------------------------------

    def _check_for_loop(self, actions: list[dict]) -> None:
        commands = [collapse_whitespace(a.get("command", "")) for a in actions if a.get("command")]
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
        self._intervene(
            "loop_detected",
            (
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
        )

    # --- syntax validation -------------------------------------------------

    def _run_probe(self, command: str, name: str) -> str:
        """Run a probe and return its findings, or "" if it found nothing.

        A probe that did not complete is reported once rather than treated as a
        clean result, so a broken check cannot masquerade as a passing one.
        """
        try:
            output = (self.env.execute({"command": command}).get("output") or "").strip()
        except Exception:
            return ""  # A probe must never fail a run it was only observing.
        if PROBE_OK not in output:
            if name not in self._broken_probes:
                self._broken_probes.add(name)
                self.logger.warning("harness probe %s did not complete: %s", name, output[:200])
            return ""
        return output.replace(PROBE_OK, "").strip()

    def _probe_syntax(self) -> str:
        """Return parse errors in files the agent has changed, or "" if clean."""
        return self._run_probe(SYNTAX_PROBE_COMMAND, "syntax")

    def _probe_repro(self) -> str:
        """Run the agent's own reproduction scripts; return failures, or ""."""
        return self._run_probe(REPRO_PROBE_COMMAND, "repro")

    def _validate_syntax(self) -> None:
        problems = self._probe_syntax()
        if problems:
            self._syntax_broken = True
            self._intervene(
                "syntax_broken",
                (
                        "<harness_validation>\n"
                        "Your last edit left a file that no longer parses. Until this is "
                        "fixed every test will fail for reasons unrelated to the task, so "
                        "repair the syntax before running anything else.\n\n"
                        f"{problems}\n"
                        "</harness_validation>"
                ),
            )
        elif self._syntax_broken:
            self._syntax_broken = False
            self._intervene(
                "syntax_recovered",
                "<harness_validation>\nThe file parses again. Continue with the task.\n</harness_validation>",
            )

    # --- structured replace tool -------------------------------------------

    def _install_replace_tool(self) -> None:
        """Ship the replace utility into the container and tell the agent it exists.

        Delivered as a container command rather than as a second tool schema so
        the model layer stays byte-identical to the baseline's — the agent still
        sees exactly one `bash` tool, and only its available commands differ.
        """
        self._replace_tool_installed = True
        source = "#!/usr/bin/env python3\n" + inspect.getsource(replace_tool)
        encoded = base64.b64encode(source.encode()).decode()
        try:
            self.env.execute(
                {"command": f"echo {encoded} | base64 -d > {REPLACE_TOOL_PATH} && chmod +x {REPLACE_TOOL_PATH}"}
            )
        except Exception:
            return  # Without it the agent simply falls back to sed.

        self._intervene(
            "replace_tool_installed",
            (
                    "<harness_tool>\n"
                    f"A safe edit command is available at `{REPLACE_TOOL_PATH}`. Prefer it over "
                    "`sed` for source edits: `sed` escapes are easy to get wrong and a botched "
                    "one silently corrupts indentation. This replaces text literally and fails "
                    "loudly unless it matches exactly once.\n\n"
                    + REPLACE_TOOL_CONTRACT + "\n"
                    "</harness_tool>"
            ),
        )

    # --- verifier-gated submission -----------------------------------------

    def _budget_nearly_spent(self) -> bool:
        limit = self.config.step_limit
        return limit > 0 and self.n_calls >= max(1, limit - SUBMIT_RESERVE)

    def _past_early_warning(self) -> bool:
        limit = self.config.step_limit
        return limit > 0 and self.n_calls >= max(1, int(limit * EARLY_WARNING_AT))

    def _warn_if_nothing_edited(self) -> None:
        """Tell the agent it has produced no patch while it can still act.

        Cheap: one deterministic `git diff`, no LLM call, said once.
        """
        if self._warned_no_changes:
            return
        diff = (self.env.execute({"command": "git diff HEAD"}).get("output") or "").strip()
        if diff:
            self._warned_no_changes = True  # Edits exist; nothing to warn about, stop checking.
            return
        self._warned_no_changes = True
        self._first_warning_call = self.n_calls
        remaining = self.config.step_limit - self.n_calls
        self._intervene(
            "no_changes_to_submit",
            (
                "<harness_intervention>\n"
                f"You are {self.n_calls} steps in with about {remaining} left, and `git diff` "
                "shows **no changes to any tracked file**. Investigation alone scores zero: "
                "only an edit to a source file can pass this task.\n\n"
                "Stop reading and make your best edit to the file you believe is at fault. "
                "You can refine it afterwards; an imperfect patch can score, an absent one "
                "cannot.\n"
                "</harness_intervention>"
            ),
        )

    def _gate_submission(self) -> None:
        """Verify, then submit, rather than trusting the agent to remember.

        Every diff here is taken against HEAD. Plain `git diff` reports only
        unstaged changes, so an agent that ran `git add` made its own correct
        patch invisible to this gate - which then reported "no changes" and
        submitted nothing. That cost a resolved instance.

        Deliberately blind to the benchmark's own FAIL_TO_PASS tests: consulting
        them would leak the evaluation into the agent. Validation here is that a
        patch exists and that what it produced still parses.
        """
        diff = (self.env.execute({"command": "git diff HEAD"}).get("output") or "").strip()

        if not diff:
            self._warn_if_nothing_edited()
            return

        if problems := self._probe_syntax():
            self._intervene(
                "unparseable_patch",
                (
                        "<harness_intervention>\n"
                        "You have changes, but the harness will not submit them because the "
                        "result does not parse. Fix this now or the work is lost:\n\n"
                        f"{problems}\n"
                        "</harness_intervention>"
                ),
            )
            return

        if not self._repro_checked:
            self._repro_checked = True
            failures = self._probe_repro()
            if failures:
                self._warned_repro_failing = True
                self._intervene(
                    "repro_still_failing",
                    (
                        "<harness_intervention>\n"
                        "You have a patch, but a reproduction script you wrote yourself still "
                        "fails. A patch that parses is not a patch that works - three of the "
                        "last run's five submissions fixed nothing.\n\n"
                        "Read the output below. If it shows the original bug, your fix is "
                        "incomplete - correct it. If it fails for an unrelated reason (missing "
                        "settings, a bad import in the script itself), your patch may be fine "
                        "and you can ignore this.\n\n"
                        f"{failures}\n"
                        "</harness_intervention>"
                    ),
                )
                return

        # Raises Submitted from the environment, which ends the run.
        self.env.execute({"command": f"echo {SUBMIT_MARKER} && git diff HEAD"})

    def query(self) -> dict:
        """Retry a model call that fails on the model's own malformed output.

        A provider-side parse failure ends the reference agent's run outright -
        it cost a baseline instance 30 of its 40 calls. Retries are charged to
        the budget, since each one is a real model call.
        """
        last_error: Exception | None = None
        for attempt in range(QUERY_RETRIES + 1):
            try:
                return super().query()
            except InterruptAgentFlow:
                raise  # Budget and submission signals must pass straight through.
            except Exception as exc:  # noqa: BLE001 - provider errors are not a fixed class
                last_error = exc
                if attempt == QUERY_RETRIES:
                    break
                self._intervene(
                    "query_retry",
                    (
                        "<harness_intervention>\n"
                        "Your last response could not be parsed as a tool call and was "
                        f"rejected by the model server ({type(exc).__name__}). Reply again "
                        "with a single, well-formed bash tool call and nothing else.\n"
                        "</harness_intervention>"
                    ),
                )
        raise last_error  # type: ignore[misc]

    def step(self) -> list[dict]:
        if not self._replace_tool_installed:
            self._install_replace_tool()
        if self.n_calls and self.n_calls - self._last_anchor >= ANCHOR_EVERY:
            self._anchor()
        if self._past_early_warning():
            self._warn_if_nothing_edited()
        if self._budget_nearly_spent():
            self._gate_submission()
        return super().step()

    # --- context engineering ------------------------------------------------

    def _restate_contract_if_misused(self, actions: list[dict], observations: list[dict]) -> None:
        """Restate the edit contract right after a malformed call.

        The contract is shown once, then buried: every observed failure came
        7k-15.5k tokens later. Restating it beside the error puts it back in
        reach at the only moment it matters.
        """
        if self._contract_reminders >= MAX_CONTRACT_REMINDERS:
            return
        used_tool = any("hreplace" in (a.get("command") or "") for a in actions)
        if not used_tool:
            return
        failed = any("REPLACE FAILED" in str(o.get("content") or "") for o in observations)
        if not failed:
            return
        self._contract_reminders += 1
        self._intervene(
            "contract_restated",
            (
                "<harness_tool>\n"
                "That edit call was malformed. The exact shape, again:\n\n"
                + REPLACE_TOOL_CONTRACT + "\n\n"
                "All three marker lines are required. If this is awkward, plain `sed` still "
                "works - just check the indentation afterwards.\n"
                "</harness_tool>"
            ),
        )

    def _anchor(self) -> None:
        """Restate where the run stands and how it ends.

        The submit protocol arrives in message two and is ~25k tokens behind by
        the end, which is where most runs lose it. This is deliberately about
        run state only - no hints about the task, which would be tuning to the
        instances rather than to the mechanism.
        """
        self._last_anchor = self.n_calls
        remaining = self.config.step_limit - self.n_calls
        stat = (self.env.execute({"command": "git diff HEAD --stat"}).get("output") or "").strip()
        patch_state = stat.splitlines()[-1].strip() if stat else "no tracked files modified yet"
        self._intervene(
            "progress_anchor",
            (
                "<harness_status>\n"
                f"Step {self.n_calls} of {self.config.step_limit}; {remaining} left.\n"
                f"Current patch: {patch_state}\n"
                "Only an edit to a source file scores. When the budget runs out the harness "
                "runs `git diff` and submits whatever is in the working tree, so make sure "
                "your intended change is actually applied.\n"
                "</harness_status>"
            ),
        )

    def execute_actions(self, message: dict) -> list[dict]:
        observations = super().execute_actions(message)
        actions = message.get("extra", {}).get("actions") or []
        if actions:
            self._validate_syntax()
            self._check_for_loop(actions)
            self._restate_contract_if_misused(actions, observations)
        return observations
