"""Tests for compaction (harness.context.compact and ContextManager.compact)."""

from __future__ import annotations

from harness.context.compact import (
    COMPACT_PROMPT,
    PROGRESS_HEADER,
    compact,
    render_transcript,
    split_task,
)
from harness.context.manager import ContextManager
from harness.models.fake import FakeModelClient
from harness.types import Message, ModelResponse, StopReason, ToolCall, Usage

SYSTEM = Message(role="system", content="sys")
TASK = Message(role="user", content="fix the bug")


def summary(text: str | None) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=text),
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=100, output_tokens=20),
    )


def turn(i: int) -> list[Message]:
    call = ToolCall(id=f"c{i}", name="read_file", arguments={"path": f"f{i}.py"})
    return [
        Message(role="assistant", content=f"thinking {i}", tool_calls=(call,)),
        Message(role="tool", content=f"body {i}", tool_call_id=f"c{i}", name="read_file"),
    ]


def history(turns: int) -> list[Message]:
    messages = [SYSTEM, TASK]
    for i in range(turns):
        messages += turn(i)
    return messages


def test_render_transcript_shows_calls_results_and_errors() -> None:
    error = Message(role="tool", content="boom", tool_call_id="x", name="grep", is_error=True)
    text = render_transcript([*turn(0), error], earlier_summary="found f0")
    assert text.startswith("Earlier summary:\nfound f0")
    assert 'agent called read_file({"path": "f0.py"})' in text
    assert "read_file result:\nbody 0" in text
    assert "grep error:\nboom" in text


def test_split_task_separates_an_earlier_summary() -> None:
    assert split_task("task") == ("task", "")
    assert split_task(f"task\n\n{PROGRESS_HEADER}\nold") == ("task", "old")


async def test_compact_folds_older_turns_into_the_task() -> None:
    client = FakeModelClient([summary("f0 and f1 read; bug is in f1")])
    messages = history(4)
    result = await compact(messages, 6, client)
    assert result is not None
    assert result.removed == 4
    assert result.usage.input_tokens == 100
    assert result.history[0] == SYSTEM
    assert result.history[1].content == (
        f"fix the bug\n\n{PROGRESS_HEADER}\nf0 and f1 read; bug is in f1"
    )
    assert result.history[2:] == messages[6:]
    (request, tools) = client.calls[0]
    assert tools is None
    assert request[0].content == COMPACT_PROMPT
    assert "body 1" in (request[1].content or "") and "body 2" not in (request[1].content or "")


async def test_compacting_again_replaces_the_old_summary() -> None:
    client = FakeModelClient([summary("first"), summary("second")])
    once = await compact(history(4), 6, client)
    assert once is not None
    again = await compact(once.history, 4, client)
    assert again is not None
    assert again.history[1].content == f"fix the bug\n\n{PROGRESS_HEADER}\nsecond"
    assert "Earlier summary:\nfirst" in (client.calls[1][0][1].content or "")


async def test_compact_with_nothing_to_summarise_or_empty_reply_is_none() -> None:
    client = FakeModelClient([summary("")])
    assert await compact(history(2), 2, client) is None
    assert await compact(history(2), 4, client) is None


async def test_manager_compacts_everything_before_the_recent_turns() -> None:
    client = FakeModelClient([summary("s")])
    manager = ContextManager(keep_recent_turns=1)
    result = await manager.compact(history(3), client)
    assert result is not None and result.removed == 4 and len(result.history) == 4
