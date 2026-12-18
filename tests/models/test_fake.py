"""Tests for harness.models.fake.FakeModelClient."""

from __future__ import annotations

import pytest

from harness.errors import RateLimitedError
from harness.models.fake import FakeModelClient
from harness.types import Message, ModelResponse, StopReason, ToolSpec


def _reply(text: str) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=text), stop_reason=StopReason.END_TURN
    )


USER = [Message(role="user", content="hi")]


async def test_fake_returns_scripted_responses_in_order() -> None:
    fake = FakeModelClient([_reply("one"), _reply("two")])
    assert (await fake.generate(USER)).text == "one"
    assert (await fake.generate(USER)).text == "two"


async def test_fake_raises_scripted_exception() -> None:
    error = RateLimitedError("slow down")
    fake = FakeModelClient([error])
    with pytest.raises(RateLimitedError) as info:
        await fake.generate(USER)
    assert info.value is error


async def test_fake_records_call_even_when_raising() -> None:
    fake = FakeModelClient([RateLimitedError("slow down")])
    with pytest.raises(RateLimitedError):
        await fake.generate(USER)
    assert len(fake.calls) == 1


async def test_fake_records_copy_of_messages_not_reference() -> None:
    fake = FakeModelClient([_reply("ok")])
    history = list(USER)
    await fake.generate(history)
    history.append(Message(role="user", content="later"))
    recorded_messages, _ = fake.calls[0]
    assert recorded_messages == USER


async def test_fake_records_tools_argument() -> None:
    spec = ToolSpec(name="read_file", description="Read a file.")
    fake = FakeModelClient([_reply("a"), _reply("b")])
    await fake.generate(USER, [spec])
    await fake.generate(USER)
    assert fake.calls[0][1] == [spec]
    assert fake.calls[1][1] is None


async def test_fake_raises_assertion_error_when_script_exhausted() -> None:
    fake = FakeModelClient([_reply("only")])
    await fake.generate(USER)
    with pytest.raises(AssertionError, match="1 response"):
        await fake.generate(USER)


def test_fake_script_unaffected_by_caller_mutating_input_list() -> None:
    script: list[ModelResponse | Exception] = [_reply("a")]
    fake = FakeModelClient(script)
    script.append(_reply("b"))
    assert fake.remaining == 1


async def test_fake_remaining_decrements_per_call() -> None:
    fake = FakeModelClient([_reply("a"), _reply("b")])
    assert fake.remaining == 2
    await fake.generate(USER)
    assert fake.remaining == 1
    await fake.generate(USER)
    assert fake.remaining == 0


def test_fake_name_is_fake() -> None:
    assert FakeModelClient([]).name == "fake"
