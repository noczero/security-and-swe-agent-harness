"""The structured replace tool.

The motivating case is the exact edit that lost the captured baseline run: the
right fix, applied with a `sed` whose escape produced one space of indentation.
"""

import ast

import pytest

from swe_harness.replace_tool import ReplacementError, apply_replacement, parse_payload

DEEPCOPY = '''    def __deepcopy__(self, memo):
        result = copy.copy(self)
        memo[id(self)] = result
        result.widget = copy.deepcopy(self.widget, memo)
        result.validators = self.validators[:]
        return result
'''


class TestApplyReplacement:
    def test_indentation_sensitive_edit_still_parses(self):
        """The case sed got wrong: the fix must land at the right indent."""
        old = "        result.validators = self.validators[:]"
        new = (
            "        result.validators = self.validators[:]\n"
            "        result.error_messages = copy.deepcopy(self.error_messages, memo)"
        )
        updated = apply_replacement(DEEPCOPY, old, new)

        assert "result.error_messages" in updated
        ast.parse("class F:\n" + updated)  # would raise IndentationError if botched

    def test_missing_target_fails_loudly(self):
        with pytest.raises(ReplacementError, match="no match"):
            apply_replacement(DEEPCOPY, "result.nonexistent = 1", "x = 1")

    def test_ambiguous_target_fails_rather_than_guessing(self):
        text = "value = 1\nvalue = 1\n"
        with pytest.raises(ReplacementError, match="ambiguous"):
            apply_replacement(text, "value = 1", "value = 2")

    def test_empty_target_is_rejected(self):
        with pytest.raises(ReplacementError):
            apply_replacement(DEEPCOPY, "", "anything")

    def test_replacement_is_literal_not_regex(self):
        text = "cost = a.b[0]\n"
        updated = apply_replacement(text, "a.b[0]", "a.b[1]")
        assert updated == "cost = a.b[1]\n"


class TestParsePayload:
    def test_extracts_old_and_new_blocks_preserving_indentation(self):
        payload = "<<<OLD\n        keep = 1\n<<<NEW\n        keep = 2\n<<<END\n"
        old, new = parse_payload(payload)

        assert old == "        keep = 1"
        assert new == "        keep = 2"

    def test_a_payload_without_a_separator_is_rejected(self):
        with pytest.raises(ReplacementError, match="<<<NEW"):
            parse_payload("just some text")

    def test_multiline_blocks_round_trip(self):
        payload = "<<<OLD\na\nb\n<<<NEW\nc\nd\ne\n<<<END\n"
        old, new = parse_payload(payload)

        assert old == "a\nb"
        assert new == "c\nd\ne"


class TestReplaceToolInstallation:
    """The tool reaching the agent, exercised through the one agent seam."""

    def test_tool_is_installed_and_announced(self, build_agent):
        from swe_harness.testing import assistant

        agent, _, env = build_agent([assistant("ls")], step_limit=1)
        agent.run("task")

        assert any("hreplace" in c for c in env.commands), "the tool must be installed in the container"
        text = " ".join(str(m.get("content", "")) for m in agent.messages)
        assert "hreplace" in text, "the agent must be told the tool exists"
        assert "<<<NEW" in text, "the agent must be shown how to call it"

    def test_installation_consumes_no_llm_budget(self, build_agent):
        from swe_harness.testing import assistant

        agent, model, _ = build_agent([assistant("ls")], step_limit=2)
        agent.run("task")

        assert agent.n_calls == 2
        assert len(model.queries) == 2

    def test_installed_only_once(self, build_agent):
        from swe_harness.testing import assistant

        agent, _, env = build_agent([assistant("ls")], step_limit=4)
        agent.run("task")

        installs = [c for c in env.commands if "chmod +x" in c and "hreplace" in c]
        assert len(installs) == 1, "setup must not repeat every step"


class TestDocumentedInvocation:
    """The example the harness teaches the model must actually work.

    Regression: markers were once shown display-indented, and the whitespace
    before the next marker leaked into the block, so an agent following the
    instructions verbatim got 'no match found'.
    """

    def test_the_exact_example_the_agent_is_shown_parses(self):
        from swe_harness.agent import HarnessAgent  # noqa: F401  (import kept local)

        payload = (
            "<<<OLD\n"
            "        result.validators = self.validators[:]\n"
            "<<<NEW\n"
            "        result.validators = self.validators[:]\n"
            "        result.error_messages = copy.deepcopy(self.error_messages, memo)\n"
            "<<<END\n"
        )
        old, new = parse_payload(payload)

        assert old == "        result.validators = self.validators[:]"
        updated = apply_replacement(DEEPCOPY, old, new)
        assert updated.count("result.error_messages =") == 1
        ast.parse("class F:\n" + updated)

    def test_indented_markers_do_not_corrupt_the_block(self):
        payload = "    <<<OLD\n        keep = 1\n    <<<NEW\n        keep = 2\n    <<<END\n"
        old, new = parse_payload(payload)

        assert old == "        keep = 1", "marker indentation must not leak into the content"
        assert new == "        keep = 2"


class TestErrorsAreSelfCorrecting:
    """14 of 17 real failures were a malformed payload.

    The agent only sees the error text, so it has to contain enough to fix the
    call — naming what is missing is not the same as showing the format.
    """

    def test_the_error_shows_a_complete_copyable_invocation(self):
        try:
            parse_payload("just some code, no separator")
        except ReplacementError as exc:
            msg = str(exc)
        assert "<<<NEW" in msg, "must name the one marker that is required"
        assert "hreplace" in msg, "must show a complete, copyable invocation"
        assert msg.count("\n") >= 4, "a one-line error did not stop the model getting it wrong"


class TestAcceptsHowTheModelActuallyWrites:
    """Measured: all 7 partial-marker failures omitted `<<<OLD`, 4 of them only that.

    The model writes the old text first and marks only the transition, which is a
    fair reading — the opening marker is redundant when the payload starts there.
    Only `<<<NEW` is load-bearing: it is the separator.
    """

    def test_leading_old_marker_is_optional(self):
        payload = "        keep = 1\n<<<NEW\n        keep = 2\n<<<END\n"
        old, new = parse_payload(payload)
        assert old == "        keep = 1"
        assert new == "        keep = 2"

    def test_trailing_end_marker_is_optional(self):
        payload = "<<<OLD\n        keep = 1\n<<<NEW\n        keep = 2\n"
        old, new = parse_payload(payload)
        assert old == "        keep = 1"
        assert new == "        keep = 2"

    def test_both_optional_markers_omitted(self):
        """The shape 4 of the failures used."""
        payload = "        keep = 1\n<<<NEW\n        keep = 2\n"
        old, new = parse_payload(payload)
        assert old == "        keep = 1"
        assert new == "        keep = 2"

    def test_the_canonical_three_marker_form_still_works(self):
        payload = "<<<OLD\na\n<<<NEW\nb\n<<<END\n"
        assert parse_payload(payload) == ("a", "b")

    def test_without_a_separator_it_still_fails_and_says_why(self):
        """No `<<<NEW` means no way to tell old from new — that must not be guessed."""
        with pytest.raises(ReplacementError, match="<<<NEW"):
            parse_payload("just a block of code with no separator\n")

    def test_indentation_survives_the_relaxed_form(self):
        payload = (
            "        result.validators = self.validators[:]\n"
            "<<<NEW\n"
            "        result.validators = self.validators[:]\n"
            "        result.error_messages = copy.deepcopy(self.error_messages, memo)\n"
        )
        old, new = parse_payload(payload)
        updated = apply_replacement(DEEPCOPY, old, new)
        ast.parse("class F:\n" + updated)
        assert updated.count("result.error_messages =") == 1
