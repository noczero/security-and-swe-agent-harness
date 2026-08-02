"""Test doubles for driving the harness agent without Docker, a model, or a network.

`Model` and `Environment` are Protocols in mini-swe-agent, so these are plain
objects implementing the same handful of methods — no patching required.
"""

from __future__ import annotations

from typing import Any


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
        for needle, result in self.responses:
            if needle in command:
                return dict(result)
        return dict(self.default)

    def get_template_vars(self, **_: Any) -> dict:
        return {}

    def serialize(self) -> dict:
        return {}
