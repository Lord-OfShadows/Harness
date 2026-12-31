"""Tests for harness.cli: argument parsing, building the client, the chat REPL, event rendering
and the stdin approver.
"""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from harness.agent.events import (
    CheckFinished,
    ContextCompacted,
    Done,
    Error,
    Event,
    ModelText,
    PermissionRequired,
    PlanCreated,
    RunStopReason,
    StepStarted,
    ToolCallRequested,
    ToolFinished,
    ToolOutcome,
)
from harness.cli import (
    EXIT_CONFIG,
    EXIT_ERROR,
    ReadFn,
    StdinApprover,
    _build_parser,
    build_client,
    build_policy,
    build_registry,
    list_mcp_tools,
    main,
    render_event,
    replay,
    run_chat,
    run_task,
)
from harness.config import Settings
from harness.errors import ServerError
from harness.mcp.config import McpServerConfig
from harness.models.fake import FakeModelClient
from harness.models.gemini import GeminiClient
from harness.models.ollama import OllamaClient
from harness.models.ratelimit import RateLimitedClient
from harness.tools.builtin.run_tests import RunTestsTool, TestCommand
from harness.tools.permissions import AutoApprover, Verdict
from harness.tracing.trace import DEFAULT_TRACE_DIR, TraceHeader, TraceWriter
from harness.types import Message, ModelResponse, StopReason, ToolCall, ToolResult, Usage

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


# --- event rendering -----------------------------------------------------------------

RUN = "run-1"


def _render(event: Event) -> str:
    out = io.StringIO()
    render_event(event, out)
    return out.getvalue()


def _finished(outcome: ToolOutcome, output: str, is_error: bool = False) -> ToolFinished:
    result = ToolResult(call_id="c1", name="read_file", output=output, is_error=is_error)
    return ToolFinished(run_id=RUN, step=1, result=result, outcome=outcome)


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (StepStarted(run_id=RUN, step=2), "-- step 2 --\n"),
        (ModelText(run_id=RUN, step=1, text="Let me look."), "Let me look.\n"),
        (
            ToolCallRequested(
                run_id=RUN, step=1, call_id="c1", name="read_file", arguments={"path": "a.py"}
            ),
            '-> read_file(path="a.py")\n',
        ),
        (
            PermissionRequired(run_id=RUN, step=1, call_id="c1", name="edit_file", reason="writes"),
            "?  edit_file needs approval: writes\n",
        ),
        (_finished("ran", "x" * 1234), "<- ok (1,234 chars)\n"),
        (_finished("failed", "no such file", True), "<- error: no such file\n"),
        (_finished("denied", "outside the repo", True), "<- denied: outside the repo\n"),
        (_finished("refused", "user refused", True), "<- refused by you\n"),
        (
            Done(
                run_id=RUN,
                reason=RunStopReason.FINISHED,
                steps=3,
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            "done after 3 step(s); tokens used: in 10, out 5\n",
        ),
        (
            Error(
                run_id=RUN,
                message="daily quota used up",
                error_type="QuotaExhaustedError",
                steps=1,
                usage=Usage(),
            ),
            "error (QuotaExhaustedError): daily quota used up\ntokens used: in ?, out ?\n",
        ),
        (
            ContextCompacted(
                run_id=RUN,
                step=5,
                removed_messages=12,
                tokens_before=52_300,
                tokens_after=9_800,
                usage=Usage(),
            ),
            "~  context compacted: 12 message(s) summarised (about 52,300 -> 9,800 tokens)\n",
        ),
        (
            PlanCreated(run_id=RUN, text="1. read\n2. fix"),
            "-- plan --\n1. read\n2. fix\n",
        ),
        (
            CheckFinished(
                run_id=RUN,
                step=3,
                check="tests",
                attempt=2,
                passed=False,
                report="$ go test\nexit code 1 (failed)\n\nFAIL gfs 0.1s\n",
            ),
            "== check tests failed (attempt 2): FAIL gfs 0.1s\n",
        ),
    ],
)
def test_render_event_prints_each_event_type(event: Event, expected: str) -> None:
    assert _render(event) == expected


@pytest.mark.parametrize(
    ("reason", "label"),
    [
        (RunStopReason.MAX_STEPS, "stopped: step limit reached"),
        (RunStopReason.TOO_MANY_ERRORS, "stopped: too many tool errors in a row"),
    ],
)
def test_render_event_names_why_the_run_stopped(reason: RunStopReason, label: str) -> None:
    assert _render(Done(run_id=RUN, reason=reason, steps=20, usage=Usage())).startswith(label)


def _tests_finished(output: str) -> ToolFinished:
    result = ToolResult(call_id="c1", name="run_tests", output=output)
    return ToolFinished(run_id=RUN, step=1, result=result, outcome="ran")


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (
            "$ pytest -q\nexit code 1 (failed)\n\nF..\n=== 1 failed, 2 passed in 0.1s ===",
            "<- tests failed (exit code 1): 1 failed, 2 passed in 0.1s\n",
        ),
        (
            "$ go test ./...\nexit code 0 (passed)\n\nok  pkg 0.2s",
            "<- tests passed (exit code 0): ok  pkg 0.2s\n",
        ),
        ("$ true\nexit code 0 (passed)", "<- tests passed (exit code 0)\n"),
        ("not the usual format", "<- ok (20 chars)\n"),
    ],
)
def test_render_event_shows_whether_tests_passed(output: str, expected: str) -> None:
    assert _render(_tests_finished(output)) == expected


def test_render_event_full_adds_indented_output() -> None:
    out = io.StringIO()
    render_event(_finished("ran", "line one\n\nline three"), out, full=True)
    assert out.getvalue() == "<- ok (20 chars)\n   | line one\n   | \n   | line three\n"


def test_render_event_truncates_long_tool_output() -> None:
    line = _render(_finished("failed", "boom " * 100, True))
    assert line.endswith("...\n")
    assert len(line) < 150


def test_render_event_shows_path_first() -> None:
    event = ToolCallRequested(
        run_id=RUN,
        step=1,
        call_id="c1",
        name="edit_file",
        arguments={"new_text": "b", "old_text": "a", "path": "x.py"},
    )
    assert _render(event) == '-> edit_file(path="x.py", new_text="b", old_text="a")\n'


def test_render_event_shortens_long_arguments_and_keeps_one_line() -> None:
    event = ToolCallRequested(
        run_id=RUN, step=1, call_id="c1", name="edit_file", arguments={"text": "a\nb" * 500}
    )
    line = _render(event)
    assert line.count("\n") == 1
    assert len(line) <= len("-> ") + 200 + 1


def test_render_event_unknown_event_fails_loudly() -> None:
    with pytest.raises(AssertionError):
        render_event(cast(Event, object()), io.StringIO())


# --- stdin approver -------------------------------------------------------------------

CALL = ToolCall(id="c1", name="edit_file", arguments={"path": "a.py"})


@pytest.mark.parametrize("answer", ["y", "yes", " YES ", "Y"])
async def test_stdin_approver_yes_approves(answer: str) -> None:
    assert await StdinApprover(read=lambda _p: answer).approve(CALL) is True


@pytest.mark.parametrize("answer", ["", "n", "no", "yep", "sure"])
async def test_stdin_approver_anything_else_refuses(answer: str) -> None:
    assert await StdinApprover(read=lambda _p: answer).approve(CALL) is False


async def test_stdin_approver_eof_refuses() -> None:
    assert await StdinApprover(read=_reader()).approve(CALL) is False


async def test_stdin_approver_prompt_names_only_the_tool() -> None:
    prompts: list[str] = []

    def read(prompt: str) -> str:
        prompts.append(prompt)
        return "n"

    await StdinApprover(read=read).approve(CALL)
    assert prompts == ["Allow edit_file? [y/N] "]


# --- build_registry and build_policy ---------------------------------------------------


def test_build_policy_allows_read_tools_and_asks_for_others() -> None:
    policy = build_policy()
    for name in ("read_file", "list_dir", "grep"):
        assert policy.decide(ToolCall(id="c", name=name)).verdict is Verdict.ALLOW
    for name in ("edit_file", "run_tests"):
        assert policy.decide(ToolCall(id="c", name=name)).verdict is Verdict.ASK


def test_build_policy_allows_the_given_names() -> None:
    policy = build_policy(["code__search_code"])
    assert policy.decide(ToolCall(id="c", name="code__search_code")).verdict is Verdict.ALLOW
    assert policy.decide(ToolCall(id="c", name="edit_file")).verdict is Verdict.ASK


async def test_build_registry_registers_the_builtin_tools(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    registry = build_registry(tmp_path)
    assert [spec.name for spec in registry.specs()] == [
        "read_file",
        "list_dir",
        "grep",
        "edit_file",
        "run_tests",
    ]
    result = await registry.execute(ToolCall(id="c", name="read_file", arguments={"path": "a.txt"}))
    assert (result.output, result.is_error) == ("hello", False)


def test_build_registry_uses_given_test_command(tmp_path: Path) -> None:
    tool = build_registry(tmp_path, TestCommand(("make", "test"))).get("run_tests")
    assert isinstance(tool, RunTestsTool)
    assert tool.command == TestCommand(("make", "test"))


def test_run_command_parses_test_command() -> None:
    args = _build_parser().parse_args(["run", "t", "--test-command", "go test -race"])
    assert args.test_command == "go test -race"


# --- run_task ---------------------------------------------------------------------------


class ClosingFake(FakeModelClient):
    closed = False

    async def aclose(self) -> None:
        self.closed = True


async def test_run_task_prints_events_closes_client_and_reports_success(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    look = ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"})
    client = ClosingFake(
        [
            ModelResponse(
                message=Message(role="assistant", content=None, tool_calls=(look,)),
                stop_reason=StopReason.TOOL_CALLS,
            ),
            _reply("It says hello."),
        ]
    )
    out = io.StringIO()
    task = "what is in a.txt?"
    ok = await run_task(task, client, tmp_path, approver=AutoApprover(False), out=out)
    assert ok is True
    assert client.closed
    assert out.getvalue().splitlines() == [
        "-- step 1 --",
        '-> read_file(path="a.txt")',
        "<- ok (5 chars)",
        "-- step 2 --",
        "It says hello.",
        "done after 2 step(s); tokens used: in ?, out ?",
    ]


async def test_run_task_returns_false_when_run_ends_with_error(tmp_path: Path) -> None:
    client = ClosingFake([ServerError("down")])
    out = io.StringIO()
    ok = await run_task("task", client, tmp_path, approver=AutoApprover(False), out=out)
    assert ok is False
    assert client.closed
    assert "error (ServerError): down" in out.getvalue()


async def test_run_task_fixes_a_bug_end_to_end(tmp_path: Path) -> None:
    """Scripted model: read the file, fix it, run the real tests, finish."""
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    check = "import calc, sys; ok = calc.add(2, 3) == 5; print('ok' if ok else 'FAIL'); "
    check += "sys.exit(0 if ok else 1)"

    def step(*calls: ToolCall) -> ModelResponse:
        return ModelResponse(
            message=Message(role="assistant", content=None, tool_calls=calls),
            stop_reason=StopReason.TOOL_CALLS,
        )

    client = ClosingFake(
        [
            step(ToolCall(id="1", name="read_file", arguments={"path": "calc.py"})),
            step(
                ToolCall(
                    id="2",
                    name="edit_file",
                    arguments={"path": "calc.py", "old_text": "a - b", "new_text": "a + b"},
                )
            ),
            step(ToolCall(id="3", name="run_tests")),
            _reply("Fixed: add() subtracted instead of adding."),
        ]
    )
    out = io.StringIO()
    ok = await run_task(
        "fix add",
        client,
        tmp_path,
        test_command=TestCommand((sys.executable, "-c", check)),
        approver=AutoApprover(True),
        out=out,
    )
    assert ok
    fixed = (tmp_path / "calc.py").read_text(encoding="utf-8")
    assert fixed == "def add(a, b):\n    return a + b\n"
    test_result = client.calls[3][0][-1]
    assert test_result.content is not None
    assert "exit code 0 (passed)" in test_result.content
    assert "?  edit_file needs approval" in out.getvalue()


# --- tracing and replay -----------------------------------------------------------------


async def test_run_task_saves_a_trace_that_replay_prints_the_same(tmp_path: Path) -> None:
    client = ClosingFake([_reply("All good.")])
    live = io.StringIO()
    traces = tmp_path / "traces"
    await run_task(
        "check", client, tmp_path, approver=AutoApprover(False), trace_dir=traces, out=live
    )
    [path] = list(traces.iterdir())
    assert live.getvalue().endswith(f"trace: {path}\n")

    replayed = io.StringIO()
    replay(None, traces, out=replayed)
    lines = replayed.getvalue().splitlines()
    assert lines[0].startswith(f"trace {path.name}: fake in {tmp_path.resolve()}")
    assert lines[1] == "task: check"
    assert lines[2:] == live.getvalue().splitlines()[:-1]


async def test_run_task_without_trace_dir_writes_nothing(tmp_path: Path) -> None:
    out = io.StringIO()
    await run_task(
        "check", ClosingFake([_reply("ok")]), tmp_path, approver=AutoApprover(False), out=out
    )
    assert "trace:" not in out.getvalue()
    assert list(tmp_path.iterdir()) == []


def test_replay_full_prints_tool_output(tmp_path: Path) -> None:
    result = ToolResult(call_id="c1", name="read_file", output="hello")
    with TraceWriter(tmp_path, TraceHeader(task="t", model="m", repo="r")) as writer:
        writer.write(ToolFinished(run_id="r1", step=1, result=result, outcome="ran"))
    short, full = io.StringIO(), io.StringIO()
    replay(writer.path, tmp_path, out=short)
    replay(writer.path, tmp_path, full=True, out=full)
    assert "   | hello" not in short.getvalue()
    assert "<- ok (5 chars)\n   | hello\n" in full.getvalue()


def test_replay_marks_an_unfinished_run(tmp_path: Path) -> None:
    with TraceWriter(tmp_path, TraceHeader(task="t", model="m", repo="r")) as writer:
        writer.write(StepStarted(run_id="r1", step=1))
    out = io.StringIO()
    replay(writer.path, tmp_path, out=out)
    assert out.getvalue().splitlines()[-2:] == [
        "-- step 1 --",
        "[trace ends early: the run did not finish]",
    ]


def test_replay_command_without_traces_exits_with_error(tmp_path: Path) -> None:
    assert main(["replay", "--trace-dir", str(tmp_path)]) == EXIT_ERROR


def test_run_parses_trace_options() -> None:
    args = _build_parser().parse_args(["run", "t", "--no-trace", "--trace-dir", "x"])
    assert (args.no_trace, args.trace_dir) == (True, Path("x"))
    assert _build_parser().parse_args(["run", "t"]).trace_dir == DEFAULT_TRACE_DIR


# --- MCP --------------------------------------------------------------------------------

TEST_SERVER = Path(__file__).parent / "fixtures" / "mcp_test_server.py"


def _test_server(name: str = "test") -> McpServerConfig:
    return McpServerConfig(name=name, command=sys.executable, args=(str(TEST_SERVER),))


async def test_run_task_uses_mcp_tools_and_stops_the_servers(tmp_path: Path) -> None:
    add = ToolCall(id="1", name="test__add", arguments={"a": 20, "b": 22})
    client = ClosingFake(
        [
            ModelResponse(
                message=Message(role="assistant", content=None, tool_calls=(add,)),
                stop_reason=StopReason.TOOL_CALLS,
            ),
            _reply("It is 42."),
        ]
    )
    out = io.StringIO()
    servers = [_test_server(), McpServerConfig(name="broken", command="no-such-server-xyz")]
    ok = await run_task(
        "add", client, tmp_path, approver=AutoApprover(True), mcp_servers=servers, out=out
    )
    assert ok and client.closed
    text = out.getvalue()
    assert "warning: MCP server broken unavailable" in text
    assert "MCP: 3 tool(s) from 2 server(s)" in text
    assert "<- ok (2 chars)" in text
    tools = client.calls[0][1]
    assert tools is not None
    assert "test__add" in [t.name for t in tools]
    assert client.calls[1][0][-1].content == "42"


async def test_run_task_runs_allowed_mcp_tools_without_asking(tmp_path: Path) -> None:
    add = ToolCall(id="1", name="test__add", arguments={"a": 1, "b": 2})
    client = ClosingFake(
        [
            ModelResponse(
                message=Message(role="assistant", content=None, tool_calls=(add,)),
                stop_reason=StopReason.TOOL_CALLS,
            ),
            _reply("3"),
        ]
    )
    server = _test_server().model_copy(update={"allow_tools": ("add",)})
    out = io.StringIO()
    ok = await run_task(
        "add", client, tmp_path, approver=AutoApprover(False), mcp_servers=[server], out=out
    )
    assert ok
    assert "needs approval" not in out.getvalue()
    assert client.calls[1][0][-1].content == "3"


async def test_list_mcp_tools_prints_tools_and_reports_failures() -> None:
    out = io.StringIO()
    assert await list_mcp_tools([], out=out)
    assert out.getvalue() == "no MCP servers configured\n"
    out = io.StringIO()
    ok = await list_mcp_tools(
        [_test_server(), McpServerConfig(name="broken", command="no-such-server-xyz")], out=out
    )
    assert not ok
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("broken: unavailable: can't start")
    assert lines[1:] == [
        "test__echo: Return the text unchanged.",
        "test__add: Add two integers.",
        "test__fail: Always fails, so clients can test tool errors.",
    ]


def test_mcp_command_with_missing_config_exits_with_config_code(tmp_path: Path) -> None:
    assert main(["mcp", "--mcp-config", str(tmp_path / "none.json")]) == EXIT_CONFIG


def test_mcp_command_lists_tools_from_config_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "mcp.json"
    entry = {"command": sys.executable, "args": [str(TEST_SERVER)]}
    config.write_text(json.dumps({"mcpServers": {"demo": entry}}), encoding="utf-8")
    assert main(["mcp", "--mcp-config", str(config)]) == 0
    assert "demo__add: Add two integers." in capsys.readouterr().out
