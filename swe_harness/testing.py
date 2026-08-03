"""Test doubles for driving the harness agent without Docker, a model, or a network.

`Model` and `Environment` are Protocols in mini-swe-agent, so these are plain
objects implementing the same handful of methods — no patching required.
"""

from __future__ import annotations

from typing import Any

from minisweagent.exceptions import Submitted

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class _Config:
    """Stand-in for the config object the real Model/Environment expose."""

    def model_dump(self, **_: Any) -> dict:
        return {}


def assistant(*commands: str, content: str = "") -> dict:
    """An assistant turn issuing zero or more shell commands."""
    return {
        "role": "assistant",
        "content": content,
        "extra": {"actions": [{"command": c} for c in commands], "cost": 0.0},
    }


def output(text: str = "", returncode: int = 0) -> dict:
    """One command result, in the shape the real environment returns."""
    return {"returncode": returncode, "output": text}


def probe_output(findings: str = "") -> dict:
    """A probe result that *completed*, carrying the sentinel the harness needs.

    Use this for probe responses rather than `output`: a probe reply without the
    sentinel means the probe itself failed, which is a different thing from
    finding nothing, and the harness treats it as such.
    """
    from swe_harness.agent import PROBE_OK

    return output((findings + "\n" + PROBE_OK).strip())


class ScriptedModel:
    """Replays a fixed list of assistant turns, one per query.

    When the script runs out, the last turn repeats — so a test can assert what
    a *stuck* agent does without writing the same turn hundreds of times.
    """

    def __init__(self, turns: list[dict]):
        assert turns, "ScriptedModel needs at least one turn"
        self.turns = turns
        self.config = _Config()
        self.queries: list[list[dict]] = []

    def query(self, messages: list[dict], **_: Any) -> dict:
        self.queries.append(list(messages))
        index = min(len(self.queries) - 1, len(self.turns) - 1)
        return dict(self.turns[index])

    def format_message(self, **kwargs: Any) -> dict:
        return dict(kwargs)

    def format_observation_messages(self, message: dict, outputs: list[dict], template_vars=None) -> list[dict]:
        return [
            {
                "role": "tool",
                "content": f"<returncode>{o['returncode']}</returncode>\n<output>\n{o['output']}</output>",
                "extra": {},
            }
            for o in outputs
        ]

    def get_template_vars(self, **_: Any) -> dict:
        return {}

    def serialize(self) -> dict:
        return {}


class NullProgressManager:
    """Absorbs the batch runner's progress reporting so tests need no UI."""

    def update_instance_status(self, *_: Any, **__: Any) -> None:
        return None


class ScriptedEnvironment:
    """A fake shell.

    `responses` maps a substring of the command to the result it should produce;
    the first matching entry wins. Anything unmatched returns `default`.
    Every executed command is recorded on `commands` for assertions.
    """

    def __init__(self, responses: list[tuple[str, dict]] | None = None, default: dict | None = None):
        self.responses = responses or []
        self.default = default or output("")
        self.commands: list[str] = []
        self.config = _Config()

    def execute(self, action: dict, cwd: str = "", **_: Any) -> dict[str, Any]:
        command = action.get("command", "")
        self.commands.append(command)
        result = dict(self.default)
        for index, (needle, response) in enumerate(self.responses):
            if needle not in command:
                continue
            if isinstance(response, list):
                # A sequence: consume one per match, the last one sticking. Lets a
                # test say "broken, then clean" without reaching past this double.
                result = dict(response[0])
                if len(response) > 1:
                    self.responses[index] = (needle, response[1:])
            else:
                result = dict(response)
            break
        self._check_finished(result)
        return result

    def _check_finished(self, result: dict) -> None:
        """Mirror the real environment: the marker on line one ends the run."""
        lines = (result.get("output") or "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == SUBMIT_MARKER and result.get("returncode") == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    def get_template_vars(self, **_: Any) -> dict:
        return {}

    def serialize(self) -> dict:
        return {}
