"""Tests for ContextManager.trim and its budget checks."""

from __future__ import annotations

import pytest

from harness.context.budget import estimate_history
from harness.context.manager import TRIMMED_PREFIX, ContextManager
from harness.types import Message, ToolCall

SYSTEM = Message(role="system", content="sys")
TASK = Message(role="user", content="task")


def turn(i: int, output_chars: int) -> list[Message]:
    call = ToolCall(id=f"c{i}", name="read_file", arguments={"path": f"f{i}"})
    return [
        Message(role="assistant", content=None, tool_calls=(call,)),
        Message(role="tool", content="x" * output_chars, tool_call_id=f"c{i}", name="read_file"),
    ]


def history(turns: int, output_chars: int = 8_000) -> list[Message]:
    messages = [SYSTEM, TASK]
    for i in range(turns):
        messages += turn(i, output_chars)
    return messages


def test_under_budget_returns_the_same_list() -> None:
    messages = history(2)
    assert ContextManager(budget_tokens=10_000).trim(messages) is messages


def test_trim_replaces_oldest_outputs_until_under_budget() -> None:
    messages = history(8)  # about 16K tokens
    manager = ContextManager(budget_tokens=10_000, keep_recent_turns=2)
    trimmed = manager.trim(messages)
    assert estimate_history(trimmed) <= 10_000
    assert len(trimmed) == len(messages)
    contents = [m.content or "" for m in trimmed if m.role == "tool"]
    assert contents[0].startswith(TRIMMED_PREFIX + "read_file removed")
    assert "8,000 characters" in contents[0]
    assert not contents[-1].startswith(TRIMMED_PREFIX)
    first_kept = next(i for i, c in enumerate(contents) if not c.startswith(TRIMMED_PREFIX))
    assert all(c.startswith(TRIMMED_PREFIX) for c in contents[:first_kept])
    assert messages[3].content == "x" * 8_000  # the input list is unchanged


def test_trim_never_touches_recent_turns() -> None:
    messages = history(3, output_chars=20_000)  # 15K tokens, all recent
    manager = ContextManager(budget_tokens=1_000, keep_recent_turns=3)
    assert manager.trim(messages) == messages
    assert manager.over_budget(messages)


def test_trim_is_idempotent() -> None:
    manager = ContextManager(budget_tokens=1_000, keep_recent_turns=1)
    once = manager.trim(history(4))
    assert manager.trim(once) == once


def test_recent_start() -> None:
    manager = ContextManager(keep_recent_turns=2)
    assert manager.recent_start(history(0)) == 2
    assert manager.recent_start(history(1)) == 2
    assert manager.recent_start(history(3)) == 4


@pytest.mark.parametrize(
    "kwargs",
    [{"budget_tokens": 999}, {"max_output_chars": 199}, {"keep_recent_turns": 0}],
)
def test_rejects_bad_limits(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ContextManager(**kwargs)
