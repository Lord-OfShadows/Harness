"""Tests for harness.context.budget and ContextManager.clip."""

from __future__ import annotations

import pytest

from harness.context.budget import (
    MESSAGE_OVERHEAD_TOKENS,
    clip_text,
    estimate_history,
    estimate_message,
    estimate_tokens,
)
from harness.context.manager import ContextManager
from harness.types import Message, ToolCall, ToolResult


def test_estimate_tokens_rounds_up() -> None:
    assert [estimate_tokens(t) for t in ("", "a", "abcd", "abcde")] == [0, 1, 1, 2]


def test_estimate_message_counts_text_and_tool_calls() -> None:
    plain = Message(role="user", content="x" * 40)
    assert estimate_message(plain) == MESSAGE_OVERHEAD_TOKENS + 10
    call = ToolCall(id="1", name="grep", arguments={"pattern": "lease"})
    with_call = Message(role="assistant", content=None, tool_calls=(call,))
    assert estimate_message(with_call) > MESSAGE_OVERHEAD_TOKENS + estimate_tokens("grep")
    assert estimate_history([plain, with_call]) == estimate_message(plain) + estimate_message(
        with_call
    )


def test_clip_text_keeps_short_text_unchanged() -> None:
    text = "short"
    assert clip_text(text, 10) is text


def test_clip_text_keeps_start_and_end() -> None:
    text = "S" * 1000 + "M" * 1000 + "E" * 1000
    clipped = clip_text(text, 300)
    assert clipped.startswith("S" * 200)
    assert clipped.endswith("E" * 100)
    assert "M" not in clipped
    assert "[... 2,700 characters cut to save context ...]" in clipped


def test_context_manager_clips_results_and_keeps_short_ones() -> None:
    manager = ContextManager(max_output_chars=300)
    short = ToolResult(call_id="1", name="read_file", output="ok")
    assert manager.clip(short) is short
    long = ToolResult(call_id="2", name="read_file", output="x" * 1000, is_error=True)
    clipped = manager.clip(long)
    assert len(clipped.output) < 400 and clipped.is_error and clipped.call_id == "2"


def test_context_manager_rejects_tiny_limits() -> None:
    with pytest.raises(ValueError):
        ContextManager(max_output_chars=10)
