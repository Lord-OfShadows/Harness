"""Command-line entry point: ``harness chat`` and ``harness run``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shlex
import sys
import textwrap
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO, assert_never

from harness.agent.events import (
    Done,
    Error,
    Event,
    ModelText,
    PermissionRequired,
    RunStopReason,
    StepStarted,
    ToolCallRequested,
    ToolFinished,
)
from harness.config import Settings, load_settings
from harness.errors import ConfigError, HarnessError, ModelError, TraceError
from harness.models.base import ModelClient
from harness.tools.builtin.edit_file import EditFileTool
from harness.tools.builtin.grep import GrepTool
from harness.tools.builtin.list_dir import ListDirTool
from harness.tools.builtin.read_file import ReadFileTool
from harness.tools.builtin.run_tests import (
    RunTestsTool,
    TestCommand,
    TestStatus,
    parse_test_status,
)
from harness.tools.permissions import Approver, PermissionPolicy, Verdict
from harness.tools.registry import ToolRegistry
from harness.tracing.trace import (
    DEFAULT_TRACE_DIR,
    TraceHeader,
    TraceWriter,
    latest_trace,
    read_trace,
)
from harness.types import Message, ModelResponse, StopReason, ToolCall, Usage

log = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2


def build_client(settings: Settings) -> ModelClient:
    """The client for ``settings.provider``, wrapped with retries (D-3)."""
    from harness.models.ratelimit import RateLimitedClient, RateLimiter
    from harness.models.retry import RetryPolicy

    policy = RetryPolicy()
    if settings.provider == "gemini":
        from harness.models.gemini import GeminiClient

        if settings.gemini_api_key is None or settings.gemini_model is None:
            raise ConfigError("provider=gemini needs GEMINI_API_KEY and GEMINI_MODEL")
        limiter = RateLimiter(settings.gemini_rpm, settings.gemini_tpm, settings.gemini_rpd)
        gemini = GeminiClient(settings.gemini_api_key, settings.gemini_model)
        return RateLimitedClient(gemini, limiter, policy)
    if settings.provider == "ollama":
        from harness.models.ollama import OllamaClient

        if settings.ollama_model is None:
            raise ConfigError("provider=ollama needs OLLAMA_MODEL")
        ollama = OllamaClient(settings.ollama_host, settings.ollama_model)
        return RateLimitedClient(ollama, None, policy)
    raise ConfigError(f"unknown provider {settings.provider!r}")


QUIT_COMMANDS = {"/exit", "/quit"}

ReadFn = Callable[[str], str]


async def run_chat(
    client: ModelClient,
    *,
    read: ReadFn = input,
    out: TextIO | None = None,
) -> None:
    """Chat with the model until ``/exit``, ``/quit``, EOF or Ctrl-C, then print the session's
    token usage.
    """
    stream = out if out is not None else sys.stdout
    history: list[Message] = []
    total = Usage()
    print(f"Chatting with {client.name}. /exit to quit.", file=stream)
    try:
        while True:
            try:
                line = read("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print(file=stream)
                break
            if not line:
                continue
            if line in QUIT_COMMANDS:
                break
            history.append(Message(role="user", content=line))
            try:
                response = await client.generate(history)
            except ModelError as exc:
                history.pop()
                print(f"error: {exc}", file=stream)
                continue
            history.append(response.message)
            total = total + response.usage
            print(_format_reply(response), file=stream)
    finally:
        print(f"tokens used: {_format_usage(total)}", file=stream)


def _format_reply(response: ModelResponse) -> str:
    text = response.text or ""
    if response.stop_reason is StopReason.BLOCKED:
        return (text + "\n" if text else "") + "[reply blocked by the provider]"
    if response.stop_reason is StopReason.MAX_TOKENS:
        return text + "\n[reply cut off: output token limit reached]"
    return text or "[empty reply]"


def _format_usage(usage: Usage) -> str:
    def show(n: int | None) -> str:
        return "?" if n is None else f"{n:,}"

    parts = [f"in {show(usage.input_tokens)}", f"out {show(usage.output_tokens)}"]
    if usage.thinking_tokens is not None:
        parts.append(f"thinking {show(usage.thinking_tokens)}")
    return ", ".join(parts)


async def _chat_and_close(client: ModelClient) -> None:
    try:
        await run_chat(client)
    finally:
        await client.aclose()


MAX_ARG_CHARS = 60
MAX_CALL_CHARS = 200
MAX_PREVIEW_CHARS = 120
FULL_OUTPUT_INDENT = "   | "


def _shorten(text: str, limit: int) -> str:
    text = text.replace("\n", "\\n")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _format_call(name: str, arguments: Mapping[str, Any]) -> str:
    """``read_file(path="src/x.py")``, with long values and long calls shortened."""
    args = ", ".join(
        f"{key}={_shorten(json.dumps(value, ensure_ascii=False, default=str), MAX_ARG_CHARS)}"
        for key, value in arguments.items()
    )
    return _shorten(f"{name}({args})", MAX_CALL_CHARS)


def _format_tool_finished(event: ToolFinished) -> str:
    output = event.result.output
    match event.outcome:
        case "ran":
            if event.result.name == "run_tests" and (status := parse_test_status(output)):
                return _format_test_status(status)
            return f"<- ok ({len(output):,} chars)"
        case "failed":
            return f"<- error: {_shorten(output, MAX_PREVIEW_CHARS)}"
        case "denied":
            return f"<- denied: {_shorten(output, MAX_PREVIEW_CHARS)}"
        case "refused":
            return "<- refused by you"
        case _:
            assert_never(event.outcome)


def _format_test_status(status: TestStatus) -> str:
    """``<- tests failed (exit code 1): 1 failed, 3 passed in 0.12s``."""
    verdict = "passed" if status.passed else "failed"
    line = f"<- tests {verdict} (exit code {status.exit_code})"
    if status.summary:
        line += f": {_shorten(status.summary, MAX_PREVIEW_CHARS)}"
    return line


_STOP_LABELS = {
    RunStopReason.FINISHED: "done",
    RunStopReason.MAX_STEPS: "stopped: step limit reached",
    RunStopReason.TOO_MANY_ERRORS: "stopped: too many tool errors in a row",
}


def render_event(event: Event, out: TextIO = sys.stdout, *, full: bool = False) -> None:
    """Print one agent event to ``out`` in a short, human-readable form.

    With ``full``, a tool's whole output follows its result line, indented.
    """
    match event:
        case StepStarted():
            line = f"-- step {event.step} --"
        case ModelText():
            line = event.text
        case ToolCallRequested():
            line = f"-> {_format_call(event.name, event.arguments)}"
        case PermissionRequired():
            line = f"?  {event.name} needs approval: {event.reason}"
        case ToolFinished():
            line = _format_tool_finished(event)
            if full and event.result.output:
                line += "\n" + textwrap.indent(
                    event.result.output, FULL_OUTPUT_INDENT, lambda _line: True
                )
        case Done():
            line = (
                f"{_STOP_LABELS[event.reason]} after {event.steps} step(s); "
                f"tokens used: {_format_usage(event.usage)}"
            )
        case Error():
            line = (
                f"error ({event.error_type}): {event.message}\n"
                f"tokens used: {_format_usage(event.usage)}"
            )
        case _:
            assert_never(event)
    print(line, file=out)


class StdinApprover:
    """``Approver`` for the CLI: asks on the terminal whether a call may run.

    Only ``y`` or ``yes`` allows; anything else, an empty line or EOF refuses.
    """

    def __init__(self, *, read: ReadFn = input) -> None:
        self._read = read

    async def approve(self, call: ToolCall) -> bool:
        prompt = f"Allow {_format_call(call.name, call.arguments)}? [y/N] "
        try:
            answer = await asyncio.to_thread(self._read, prompt)
        except EOFError:
            return False
        return answer.strip().lower() in {"y", "yes"}


READ_ONLY_TOOLS = ("read_file", "list_dir", "grep")


def build_registry(root: Path, test_command: TestCommand | None = None) -> ToolRegistry:
    """The built-in tools, bound to ``root``. ``test_command`` overrides the detected one."""
    registry = ToolRegistry()
    registry.register(ReadFileTool(root))
    registry.register(ListDirTool(root))
    registry.register(GrepTool(root))
    registry.register(EditFileTool(root))
    registry.register(RunTestsTool(root, test_command))
    return registry


def build_policy() -> PermissionPolicy:
    """The CLI's default policy: reading tools are ``Verdict.ALLOW``, everything else
    ``Verdict.ASK``.
    """
    return PermissionPolicy({name: Verdict.ALLOW for name in READ_ONLY_TOOLS}, default=Verdict.ASK)


async def run_task(
    task: str,
    client: ModelClient,
    root: Path,
    *,
    test_command: TestCommand | None = None,
    approver: Approver | None = None,
    trace_dir: Path | None = None,
    out: TextIO | None = None,
) -> bool:
    """Run the agent on ``task`` in ``root``, print its events, and close ``client``.

    Events are also written to a trace in ``trace_dir`` unless it is ``None``.
    Returns ``False`` if the run ended with ``Error``.
    """
    from harness.agent.loop import AgentCore

    core = AgentCore(
        client=client,
        registry=build_registry(root, test_command),
        policy=build_policy(),
        approver=approver if approver is not None else StdinApprover(),
    )
    stream = out if out is not None else sys.stdout
    trace = None
    if trace_dir is not None:
        header = TraceHeader(task=task, model=client.name, repo=str(root.resolve()))
        trace = TraceWriter(trace_dir, header)
    ok = True
    try:
        async for event in core.run_loop(task):
            if trace is not None:
                trace.write(event)
            render_event(event, stream)
            ok = not isinstance(event, Error)
    finally:
        await client.aclose()
        if trace is not None:
            trace.close()
            if trace.path is not None:
                print(f"trace: {trace.path}", file=stream)
    return ok


def replay(
    path: Path | None, trace_dir: Path, *, full: bool = False, out: TextIO | None = None
) -> None:
    """Print a saved run as it looked live: ``path``, or the newest trace in ``trace_dir``.

    With ``full``, every tool's whole output is printed too.

    Raises:
        TraceError: if there is no trace, or it can't be read.
    """
    stream = out if out is not None else sys.stdout
    if path is None:
        path = latest_trace(trace_dir)
        if path is None:
            raise TraceError(f"no traces in {trace_dir}")
    header, events = read_trace(path)
    started = header.started_at.strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"trace {path.name}: {header.model} in {header.repo}, {started}", file=stream)
    print(f"task: {header.task}", file=stream)
    for event in events:
        render_event(event, stream, full=full)
    if not events or not isinstance(events[-1], Done | Error):
        print("[trace ends early: the run did not finish]", file=stream)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness", description="A small coding agent.")
    parser.add_argument(
        "-v", "--verbose", action="count", default=0, help="-v for INFO, -vv for DEBUG"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="interactive chat with the configured model")
    chat.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        help="override MODEL_PROVIDER from the environment",
    )

    run = sub.add_parser("run", help="run the agent on a task in a repository")
    run.add_argument("task", help="what the agent should do, in plain words")
    run.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="repository the agent works in (default: current directory)",
    )
    run.add_argument(
        "--test-command",
        help='command run_tests runs, e.g. "go test" (default: detected from the repo)',
    )
    run.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        help="override MODEL_PROVIDER from the environment",
    )
    run.add_argument(
        "--trace-dir",
        type=Path,
        default=DEFAULT_TRACE_DIR,
        help=f"where to save the run's trace (default: {DEFAULT_TRACE_DIR})",
    )
    run.add_argument("--no-trace", action="store_true", help="don't save a trace")

    rep = sub.add_parser("replay", help="print a saved run trace")
    rep.add_argument("trace", nargs="?", type=Path, help="trace file (default: the newest)")
    rep.add_argument("--full", action="store_true", help="also print every tool's full output")
    rep.add_argument(
        "--trace-dir",
        type=Path,
        default=DEFAULT_TRACE_DIR,
        help=f"where to look for the newest trace (default: {DEFAULT_TRACE_DIR})",
    )
    return parser


def _setup_logging(verbosity: int) -> None:
    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, run the chosen command, and return a process exit code."""
    args = _build_parser().parse_args(argv)
    _setup_logging(args.verbose)

    try:
        if args.command == "chat":
            settings = load_settings(provider=args.provider)
            client = build_client(settings)
            asyncio.run(_chat_and_close(client))
        elif args.command == "run":
            if not args.repo.is_dir():
                raise ConfigError(f"--repo {args.repo} is not a directory")
            settings = load_settings(provider=args.provider)
            client = build_client(settings)
            test_command = (
                TestCommand(tuple(shlex.split(args.test_command))) if args.test_command else None
            )
            trace_dir = None if args.no_trace else args.trace_dir
            finished = asyncio.run(
                run_task(
                    args.task,
                    client,
                    args.repo,
                    test_command=test_command,
                    trace_dir=trace_dir,
                )
            )
            if not finished:
                return EXIT_ERROR
        elif args.command == "replay":
            replay(args.trace, args.trace_dir, full=args.full)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except HarnessError as exc:
        log.debug("unhandled harness error", exc_info=True)
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        return EXIT_OK
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
