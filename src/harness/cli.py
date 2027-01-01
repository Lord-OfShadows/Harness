"""Command-line entry point: ``harness chat`` and ``harness run``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shlex
import sys
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, assert_never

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
)
from harness.config import Settings, load_settings
from harness.context.manager import ContextManager
from harness.errors import ConfigError, HarnessError, ModelError, TraceError
from harness.evals.runner import EvalOptions
from harness.mcp.config import DEFAULT_MCP_CONFIG, McpServerConfig, load_mcp_config
from harness.mcp.connect import connect_servers
from harness.mcp.tool import McpTool
from harness.memory.notes import DEFAULT_MEMORY_DIR, NotesStore, RememberTool
from harness.memory.prompt import build_system_prompt, read_instructions
from harness.memory.skills import (
    USER_SKILLS_DIR,
    LoadSkillTool,
    SkillError,
    load_skills,
    pick_skills,
    skill_dirs,
)
from harness.models.base import ModelClient
from harness.patterns.check import AllChecks, Checker, TestsCheck
from harness.patterns.plan import Planner
from harness.patterns.spec import ReviewCheck, load_spec, spec_task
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

if TYPE_CHECKING:
    from harness.agent.loop import AgentCore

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
LEADING_ARGS = ("path",)


def _shorten(text: str, limit: int) -> str:
    text = text.replace("\n", "\\n")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _format_call(name: str, arguments: Mapping[str, Any]) -> str:
    """``read_file(path="src/x.py")``, with long values and long calls shortened.

    ``path`` comes first; other arguments keep the model's order (Gemini sorts them).
    """
    keys = sorted(arguments, key=lambda key: key not in LEADING_ARGS)
    args = ", ".join(f"{key}={_format_value(arguments[key])}" for key in keys)
    return _shorten(f"{name}({args})", MAX_CALL_CHARS)


def _format_value(value: Any) -> str:
    return _shorten(json.dumps(value, ensure_ascii=False, default=str), MAX_ARG_CHARS)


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


def _format_check(event: CheckFinished) -> str:
    """``== check tests failed (attempt 1): 1 failed, 3 passed in 0.12s``."""
    verdict = "passed" if event.passed else "failed"
    lines = [line.strip() for line in event.report.splitlines() if line.strip()]
    summary = f": {_shorten(lines[-1], MAX_PREVIEW_CHARS)}" if lines else ""
    return f"== check {event.check} {verdict} (attempt {event.attempt}){summary}"


_STOP_LABELS = {
    RunStopReason.FINISHED: "done",
    RunStopReason.MAX_STEPS: "stopped: step limit reached",
    RunStopReason.TOO_MANY_ERRORS: "stopped: too many tool errors in a row",
    RunStopReason.CHECK_FAILED: "stopped: the self-check still fails",
}


def render_event(event: Event, out: TextIO = sys.stdout, *, full: bool = False) -> None:
    """Print one agent event to ``out`` in a short, human-readable form.

    With ``full``, a tool's whole output follows its result line, indented.
    """
    match event:
        case PlanCreated():
            line = f"-- plan --\n{event.text}"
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
        case ContextCompacted():
            line = (
                f"~  context compacted: {event.removed_messages} message(s) summarised "
                f"(about {event.tokens_before:,} -> {event.tokens_after:,} tokens)"
            )
        case CheckFinished():
            line = _format_check(event)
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

    The prompt names only the tool: the ``->`` line just above already shows the call.

    Only ``y`` or ``yes`` allows; anything else, an empty line or EOF refuses.
    """

    def __init__(self, *, read: ReadFn = input) -> None:
        self._read = read

    async def approve(self, call: ToolCall) -> bool:
        prompt = f"Allow {call.name}? [y/N] "
        try:
            answer = await asyncio.to_thread(self._read, prompt)
        except EOFError:
            return False
        return answer.strip().lower() in {"y", "yes"}


READ_ONLY_TOOLS = ("read_file", "list_dir", "grep", "load_skill", "remember")
"""Allowed without asking. ``remember`` writes only to the notes file outside the repo."""


def build_registry(root: Path, test_command: TestCommand | None = None) -> ToolRegistry:
    """The built-in tools, bound to ``root``. ``test_command`` overrides the detected one."""
    registry = ToolRegistry()
    registry.register(ReadFileTool(root))
    registry.register(ListDirTool(root))
    registry.register(GrepTool(root))
    registry.register(EditFileTool(root))
    registry.register(RunTestsTool(root, test_command))
    return registry


def build_policy(allowed: Iterable[str] = ()) -> PermissionPolicy:
    """The CLI's default policy: reading tools and ``allowed`` are ``Verdict.ALLOW``,
    everything else ``Verdict.ASK``.
    """
    names = (*READ_ONLY_TOOLS, *allowed)
    return PermissionPolicy({name: Verdict.ALLOW for name in names}, default=Verdict.ASK)


def allowed_mcp_tools(tools: Sequence[McpTool], servers: Sequence[McpServerConfig]) -> list[str]:
    """Names of the MCP tools that their server's ``allowTools`` lets run without asking."""
    allow = {server.name: set(server.allow_tools) for server in servers}
    return [tool.name for tool in tools if tool.info.name in allow.get(tool.client.name, ())]


async def run_task(
    task: str,
    client: ModelClient,
    root: Path,
    *,
    test_command: TestCommand | None = None,
    approver: Approver | None = None,
    trace_dir: Path | None = None,
    mcp_servers: Sequence[McpServerConfig] = (),
    memory_dir: Path | None = None,
    skills_dir: Path | None = None,
    skill_names: Sequence[str] = (),
    context: ContextManager | None = None,
    plan: bool = False,
    check: bool = False,
    spec: str | None = None,
    out: TextIO | None = None,
) -> bool:
    """Run the agent on ``task`` in ``root``, print its events, and close ``client``.

    Events are also written to a trace in ``trace_dir`` unless it is ``None``. Tools of
    ``mcp_servers`` are added to the registry; the servers are stopped afterwards.
    With ``memory_dir``, the repo's notes are in the prompt and ``remember`` is available.
    Skills come from the repo and ``skills_dir``; ``skill_names`` are preloaded.
    ``context`` keeps the history within its budget (none: the history is never shortened).
    With ``plan``, the model writes a plan before the first step (D-69). With ``check``,
    the tests run after each final answer and failures go back to the model (D-70).
    With ``spec`` (the spec's text; ``task`` should come from ``spec_task``), the run also
    plans, and a review against the spec joins the checks; tests run if a command is known
    (D-71).
    Returns ``False`` if the run ended with ``Error`` or a failing self-check.

    Raises:
        ConfigError: if a name in ``skill_names`` matches no skill, or ``check`` is set
            but no test command is known.
    """
    stream = out if out is not None else sys.stdout
    async with AsyncExitStack() as stack:
        stack.push_async_callback(client.aclose)
        registry = build_registry(root, test_command)
        system_prompt = _add_memory(registry, root, memory_dir, skills_dir, skill_names, stream)
        mcp_tools = await _connect_mcp(mcp_servers, stack, stream)
        for tool in mcp_tools:
            registry.register(tool)
        from harness.agent.loop import AgentCore

        core = AgentCore(
            client=client,
            registry=registry,
            policy=build_policy(allowed_mcp_tools(mcp_tools, mcp_servers)),
            approver=approver if approver is not None else StdinApprover(),
            system_prompt=system_prompt,
            context=context,
            planner=Planner() if plan or spec is not None else None,
            checker=_build_checker(registry, check=check, spec=spec),
        )
        return await _run_and_render(task, client, root, core, trace_dir, stream)


def _build_checker(registry: ToolRegistry, *, check: bool, spec: str | None) -> Checker | None:
    checks: list[Checker] = []
    if check or spec is not None:
        tool = registry.get("run_tests")
        if isinstance(tool, RunTestsTool) and tool.command is not None:
            checks.append(TestsCheck(registry))
        elif check:
            raise ConfigError("--check needs a test command: none was detected; use --test-command")
    if spec is not None:
        checks.append(ReviewCheck(spec))
    if not checks:
        return None
    return checks[0] if len(checks) == 1 else AllChecks(checks)


def _add_memory(
    registry: ToolRegistry,
    root: Path,
    memory_dir: Path | None,
    skills_dir: Path | None,
    skill_names: Sequence[str],
    stream: TextIO,
) -> str:
    """Register the memory and skill tools and return the system prompt (D-64, D-65)."""
    from harness.agent.loop import SYSTEM_PROMPT

    notes: list[str] = []
    if memory_dir is not None:
        store = NotesStore.for_repo(root, memory_dir)
        notes = store.notes()
        registry.register(RememberTool(store))
    dirs = skill_dirs(root, skills_dir) if skills_dir is not None else [skill_dirs(root)[0]]
    skills, warnings = load_skills(dirs)
    for warning in warnings:
        print(f"warning: {warning}", file=stream)
    try:
        preloaded = pick_skills(skills, skill_names)
    except SkillError as exc:
        raise ConfigError(str(exc)) from None
    if skills:
        registry.register(LoadSkillTool(skills))
    return build_system_prompt(
        SYSTEM_PROMPT,
        instructions=read_instructions(root),
        notes=notes,
        skills=skills,
        preloaded=preloaded,
    )


async def _connect_mcp(
    servers: Sequence[McpServerConfig], stack: AsyncExitStack, stream: TextIO
) -> list[McpTool]:
    if not servers:
        return []

    def warn(name: str, exc: Exception) -> None:
        print(f"warning: MCP server {name} unavailable, continuing without it: {exc}", file=stream)

    tools = await connect_servers(list(servers), stack, on_error=warn)
    print(f"MCP: {len(tools)} tool(s) from {len(servers)} server(s)", file=stream)
    return tools


async def _run_and_render(
    task: str,
    client: ModelClient,
    root: Path,
    core: AgentCore,
    trace_dir: Path | None,
    stream: TextIO,
) -> bool:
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
            ok = not _failed(event)
    finally:
        if trace is not None:
            trace.close()
            if trace.path is not None:
                print(f"trace: {trace.path}", file=stream)
    return ok


def _failed(event: Event) -> bool:
    """Whether ``event`` ends a run as a failure (exit code 1)."""
    if isinstance(event, Error):
        return True
    return isinstance(event, Done) and event.reason is RunStopReason.CHECK_FAILED


async def list_mcp_tools(servers: Sequence[McpServerConfig], out: TextIO | None = None) -> bool:
    """Connect to each server and print its tools. Returns ``False`` if any failed."""
    stream = out if out is not None else sys.stdout
    if not servers:
        print("no MCP servers configured", file=stream)
        return True
    failed: list[str] = []

    def report(name: str, exc: Exception) -> None:
        failed.append(name)
        print(f"{name}: unavailable: {exc}", file=stream)

    async with AsyncExitStack() as stack:
        tools = await connect_servers(list(servers), stack, on_error=report)
    for tool in tools:
        print(f"{tool.name}: {_shorten(tool.description, MAX_PREVIEW_CHARS)}", file=stream)
    return not failed


DEFAULT_EVAL_TASKS = Path("evals") / "tasks" / "bugfix.json"
DEFAULT_RESULTS_DIR = Path("evals") / "results"


async def run_evals(
    tasks_file: Path,
    client: ModelClient,
    options: EvalOptions,
    *,
    task_ids: Sequence[str] = (),
    label: str | None = None,
    results_dir: Path | None = DEFAULT_RESULTS_DIR,
    trace_dir: Path | None = None,
    keep_workspaces: Path | None = None,
    out: TextIO | None = None,
) -> bool:
    """Run eval tasks, print a line per task and a summary, and close ``client``.

    Returns ``False`` if the run stopped early (e.g. the daily quota ran out).

    Raises:
        ConfigError: if the task file is invalid or a task id is unknown.
    """
    from datetime import UTC, datetime

    from harness.evals.report import format_result, format_summary, options_label, results_filename
    from harness.evals.runner import run_eval
    from harness.evals.tasks import load_task_set

    stream = out if out is not None else sys.stdout
    try:
        task_set = load_task_set(tasks_file).select(list(task_ids))
        name = label or options_label(options)
        path = None
        if results_dir is not None:
            path = results_dir / results_filename(datetime.now(UTC), client.name, name)
        print(
            f"{task_set.name}: {len(task_set.tasks)} task(s) with {client.name} ({name})",
            file=stream,
        )
        run = await run_eval(
            task_set,
            client,
            options,
            label=name,
            results_path=path,
            trace_dir=trace_dir,
            on_result=lambda result: print(format_result(result), file=stream, flush=True),
            keep_workspaces=keep_workspaces,
        )
    finally:
        await client.aclose()
    print(format_summary(run), file=stream)
    if path is not None:
        print(f"results: {path}", file=stream)
    return run.complete


def eval_report(paths: Sequence[Path], out: TextIO | None = None) -> None:
    """Print saved eval runs side by side.

    Raises:
        ConfigError: if a file can't be read as an eval run.
    """
    from pydantic import ValidationError

    from harness.evals.report import format_comparison
    from harness.evals.runner import load_run

    stream = out if out is not None else sys.stdout
    runs = []
    for path in paths:
        try:
            runs.append(load_run(path))
        except (OSError, ValueError, ValidationError) as exc:
            raise ConfigError(f"can't read eval results {path}: {exc}") from None
    print(format_comparison(runs), file=stream)


def show_notes(
    root: Path, memory_dir: Path, *, clear: bool = False, out: TextIO | None = None
) -> None:
    """Print the repository's saved notes, or delete them with ``clear``."""
    stream = out if out is not None else sys.stdout
    store = NotesStore.for_repo(root, memory_dir)
    if clear:
        store.clear()
        print(f"deleted the notes for {root.resolve()}", file=stream)
        return
    notes = store.notes()
    if not notes:
        print(f"no notes for {root.resolve()}", file=stream)
    for note in notes:
        print(f"- {note}", file=stream)


def list_skills(root: Path, skills_dir: Path, out: TextIO | None = None) -> None:
    """Print every skill the agent would see in ``root``, and any skipped ones."""
    stream = out if out is not None else sys.stdout
    skills, warnings = load_skills(skill_dirs(root, skills_dir))
    if not skills:
        print("no skills found", file=stream)
    for skill in skills:
        print(f"{skill.name}: {skill.description} ({skill.path})", file=stream)
    for warning in warnings:
        print(f"warning: {warning}", file=stream)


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


def serve_api(host: str, port: int) -> None:
    """Run the API with uvicorn until interrupted (settings from the environment, D-81)."""
    try:
        import uvicorn

        from harness.api.app import app_from_env
    except ImportError:
        raise ConfigError("the API needs the api extra: uv sync --extra api") from None
    uvicorn.run(app_from_env(), host=host, port=port, log_level="info")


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
    run.add_argument("task", nargs="?", help="what the agent should do, in plain words")
    run.add_argument(
        "--spec",
        type=Path,
        metavar="FILE",
        help="take the task from a spec file with acceptance criteria (plans and checks too)",
    )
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
    run.add_argument(
        "--mcp-config",
        type=Path,
        help=f"MCP servers to connect to (default: {DEFAULT_MCP_CONFIG}, if it exists)",
    )

    run.add_argument(
        "--skill",
        action="append",
        default=[],
        metavar="NAME",
        help="put this skill's instructions in the prompt (repeatable)",
    )
    run.add_argument(
        "--plan", action="store_true", help="have the model write a plan before it starts"
    )
    run.add_argument(
        "--check",
        action="store_true",
        help="run the tests after the final answer and send failures back to the model",
    )
    run.add_argument(
        "--no-memory", action="store_true", help="don't read or save notes for this repo"
    )

    ev = sub.add_parser("eval", help="run the agent on the bug-fix eval tasks and grade it")
    ev.add_argument(
        "tasks", nargs="?", type=Path, default=DEFAULT_EVAL_TASKS, help="task file (JSON)"
    )
    ev.add_argument("--task", action="append", default=[], metavar="ID", help="only this task")
    ev.add_argument("--plan", action="store_true", help="plan before each task")
    ev.add_argument("--check", action="store_true", help="self-check with the tests")
    ev.add_argument("--label", help="name for this run (default: from the options)")
    ev.add_argument("--max-steps", type=int, default=20)
    ev.add_argument("--timeout", type=float, default=600.0, help="seconds per task")
    ev.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ev.add_argument("--keep", type=Path, metavar="DIR", help="keep the task workspaces here")
    ev.add_argument("--no-trace", action="store_true", help="don't save traces")
    ev.add_argument("--provider", choices=["gemini", "ollama"])

    report = sub.add_parser("eval-report", help="compare saved eval runs")
    report.add_argument("results", nargs="+", type=Path, help="results files")

    notes = sub.add_parser("notes", help="show the agent's saved notes for a repository")
    notes.add_argument("--repo", type=Path, default=Path("."))
    notes.add_argument("--clear", action="store_true", help="delete them")

    skills = sub.add_parser("skills", help="list the skills available in a repository")
    skills.add_argument("--repo", type=Path, default=Path("."))

    mcp = sub.add_parser("mcp", help="list the tools of the configured MCP servers")
    mcp.add_argument("--mcp-config", type=Path, help=f"default: {DEFAULT_MCP_CONFIG}")

    serve = sub.add_parser("serve", help="run the HTTP API (needs the api extra)")
    serve.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to listen on every interface")
    serve.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="default: $PORT or 8000",
    )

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


def _mcp_servers(path: Path | None) -> list[McpServerConfig]:
    """Servers from ``path`` (must exist), or from the default file if there is one."""
    if path is not None:
        return load_mcp_config(path, required=True)
    return load_mcp_config(DEFAULT_MCP_CONFIG)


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
            if (args.task is None) == (args.spec is None):
                raise ConfigError("give either a task or --spec FILE")
            spec = load_spec(args.spec) if args.spec is not None else None
            task = spec_task(spec) if spec is not None else args.task
            settings = load_settings(provider=args.provider)
            client = build_client(settings)
            test_command = (
                TestCommand(tuple(shlex.split(args.test_command))) if args.test_command else None
            )
            trace_dir = None if args.no_trace else args.trace_dir
            servers = _mcp_servers(args.mcp_config)
            finished = asyncio.run(
                run_task(
                    task,
                    client,
                    args.repo,
                    test_command=test_command,
                    trace_dir=trace_dir,
                    mcp_servers=servers,
                    memory_dir=None if args.no_memory else DEFAULT_MEMORY_DIR,
                    skills_dir=USER_SKILLS_DIR,
                    skill_names=args.skill,
                    context=ContextManager(budget_tokens=settings.context_tokens),
                    plan=args.plan,
                    check=args.check,
                    spec=spec,
                )
            )
            if not finished:
                return EXIT_ERROR
        elif args.command == "serve":
            serve_api(args.host, args.port)
        elif args.command == "mcp":
            if not asyncio.run(list_mcp_tools(_mcp_servers(args.mcp_config))):
                return EXIT_ERROR
        elif args.command == "eval":
            settings = load_settings(provider=args.provider)
            try:
                options = EvalOptions(
                    plan=args.plan,
                    check=args.check,
                    max_steps=args.max_steps,
                    context_tokens=settings.context_tokens,
                    timeout=args.timeout,
                )
            except ValueError as exc:
                raise ConfigError(str(exc)) from None
            client = build_client(settings)
            complete = asyncio.run(
                run_evals(
                    args.tasks,
                    client,
                    options,
                    task_ids=args.task,
                    label=args.label,
                    results_dir=args.results_dir,
                    trace_dir=None if args.no_trace else DEFAULT_TRACE_DIR,
                    keep_workspaces=args.keep,
                )
            )
            if not complete:
                return EXIT_ERROR
        elif args.command == "eval-report":
            eval_report(args.results)
        elif args.command == "notes":
            show_notes(args.repo, DEFAULT_MEMORY_DIR, clear=args.clear)
        elif args.command == "skills":
            list_skills(args.repo, USER_SKILLS_DIR)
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
