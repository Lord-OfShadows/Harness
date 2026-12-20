"""Tests for harness.cli: argument parsing, building the client, the chat REPL, event rendering
and the stdin approver.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import pytest

from harness.cli import EXIT_CONFIG, ReadFn, _build_parser, build_client, main, run_chat
from harness.config import Settings
from harness.errors import ServerError
from harness.models.fake import FakeModelClient
from harness.models.gemini import GeminiClient
from harness.models.ollama import OllamaClient
from harness.models.ratelimit import RateLimitedClient
from harness.types import Message, ModelResponse, StopReason, Usage

# --- argument parsing ----------------------------------------------------------------


def test_run_command_parses_task_and_repo() -> None:
    args = _build_parser().parse_args(["run", "fix the test", "--repo", "some/dir"])
    assert (args.command, args.task, args.repo) == ("run", "fix the test", Path("some/dir"))


def test_run_with_missing_repo_exits_with_config_code(tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    assert main(["run", "task", "--repo", str(missing)]) == EXIT_CONFIG


def test_chat_without_gemini_key_exits_with_config_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    assert main(["chat", "--provider", "gemini"]) == EXIT_CONFIG


# --- build_client ----------------------------------------------------------------


def test_build_client_gemini_is_rate_limited() -> None:
    settings = Settings(provider="gemini", gemini_api_key="k", gemini_model="m", gemini_rpd=7)
    client = build_client(settings)
    assert isinstance(client, RateLimitedClient)
    assert client.name == "gemini:m"
    assert client.limiter is not None
    assert client.limiter.remaining_today() == 7
    assert isinstance(client._inner, GeminiClient)


async def test_build_client_ollama_has_retries_but_no_limiter() -> None:
    client = build_client(Settings(provider="ollama", ollama_model="llama"))
    assert isinstance(client, RateLimitedClient)
    assert client.limiter is None
    assert isinstance(client._inner, OllamaClient)
    await client.aclose()


# --- run_chat --------------------------------------------------------------------


def _reply(
    text: str | None, stop: StopReason = StopReason.END_TURN, usage: Usage | None = None
) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=text), stop_reason=stop, usage=usage or Usage()
    )


def _reader(*lines: str) -> ReadFn:
    """A ``read`` function returning ``lines`` in order, then raising EOFError."""
    feed: Iterator[str] = iter(lines)

    def read(_prompt: str) -> str:
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    return read


async def _chat(fake: FakeModelClient, *lines: str) -> str:
    out = io.StringIO()
    await run_chat(fake, read=_reader(*lines), out=out)
    return out.getvalue()


async def test_chat_sends_whole_history_each_turn() -> None:
    fake = FakeModelClient([_reply("one"), _reply("two")])
    output = await _chat(fake, "hi", "again")
    assert "one" in output and "two" in output
    second_call, tools = fake.calls[1]
    assert [m.role for m in second_call] == ["user", "assistant", "user"]
    assert tools is None


async def test_chat_skips_empty_lines() -> None:
    fake = FakeModelClient([_reply("ok")])
    await _chat(fake, "", "   ", "hi")
    assert len(fake.calls) == 1


@pytest.mark.parametrize("command", ["/exit", "/quit"])
async def test_chat_quit_commands_stop_without_calling_model(command: str) -> None:
    fake = FakeModelClient([])
    output = await _chat(fake, command, "never sent")
    assert fake.calls == []
    assert "tokens used" in output


async def test_chat_prints_total_usage_on_exit() -> None:
    fake = FakeModelClient(
        [
            _reply("a", usage=Usage(input_tokens=10, output_tokens=2)),
            _reply("b", usage=Usage(input_tokens=20, output_tokens=3)),
        ]
    )
    output = await _chat(fake, "x", "y")
    assert "tokens used: in 30, out 5" in output


async def test_chat_model_error_is_printed_and_failed_turn_dropped() -> None:
    fake = FakeModelClient([ServerError("overloaded"), _reply("recovered")])
    output = await _chat(fake, "first", "second")
    assert "error: overloaded" in output
    assert "recovered" in output
    after_error, _ = fake.calls[1]
    assert [m.content for m in after_error] == ["second"]


async def test_chat_marks_blocked_and_cut_off_replies() -> None:
    fake = FakeModelClient(
        [_reply(None, StopReason.BLOCKED), _reply("partial", StopReason.MAX_TOKENS)]
    )
    output = await _chat(fake, "a", "b")
    assert "[reply blocked by the provider]" in output
    assert "partial\n[reply cut off" in output


# --- event rendering and approval (waiting on the event fields, D-5) ---------------


def test_render_event_prints_each_event_type() -> None:
    pytest.skip("TODO")


def test_render_event_truncates_long_tool_output() -> None:
    pytest.skip("TODO")


def test_render_event_unknown_event_fails_loudly() -> None:
    pytest.skip("TODO")


async def test_stdin_approver_yes_approves() -> None:
    pytest.skip("TODO")


async def test_stdin_approver_empty_line_refuses() -> None:
    pytest.skip("TODO")


async def test_stdin_approver_eof_refuses() -> None:
    pytest.skip("TODO")


def test_build_policy_allows_read_tools_and_asks_for_others() -> None:
    pytest.skip("TODO")


def test_build_registry_registers_read_file_and_list_dir() -> None:
    pytest.skip("TODO")
