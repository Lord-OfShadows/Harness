"""Running the agent on eval tasks and grading the result (D-75)."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.agent.events import Done, Error, Event
from harness.agent.loop import DEFAULT_MAX_STEPS, AgentCore
from harness.config import DEFAULT_CONTEXT_TOKENS
from harness.context.manager import ContextManager
from harness.errors import ToolError
from harness.evals.tasks import EvalTask, TaskSet, fingerprint, prepare_workspace
from harness.models.base import ModelClient
from harness.patterns.check import TestsCheck
from harness.patterns.plan import Planner
from harness.tools.builtin.run_tests import (
    RunTestsArgs,
    RunTestsTool,
    TestCommand,
    parse_test_status,
)
from harness.tools.permissions import AutoApprover
from harness.tracing.trace import TraceHeader, TraceWriter

DEFAULT_TASK_TIMEOUT = 600.0

TASK_PROMPT = """\
{issue}

Fix this in the repository's code. Don't change the tests: they describe the intended \
behaviour."""


class EvalOptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    plan: bool = False
    check: bool = False
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1)
    context_tokens: int = Field(default=DEFAULT_CONTEXT_TOKENS, ge=1_000)
    timeout: float = Field(default=DEFAULT_TASK_TIMEOUT, gt=0)


class TaskResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    repo: str
    passed: bool
    tests_passed: bool
    tampered: list[str] = Field(default_factory=list)
    """Protected files the agent changed; any makes the task fail."""
    stop: str
    """The ``Done`` reason, ``error:<type>`` or ``timeout``."""
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    trace: str | None = None
    """The trace's file name in the trace folder (not a full path, so results can be shared)."""


class EvalSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    tasks: int
    passed: int
    pass_rate: float
    mean_steps: float
    input_tokens: int
    output_tokens: int
    seconds: float

    @classmethod
    def of(cls, results: list[TaskResult]) -> EvalSummary:
        n = len(results)
        passed = sum(r.passed for r in results)
        return cls(
            tasks=n,
            passed=passed,
            pass_rate=round(passed / n, 3) if n else 0.0,
            mean_steps=round(sum(r.steps for r in results) / n, 1) if n else 0.0,
            input_tokens=sum(r.input_tokens for r in results),
            output_tokens=sum(r.output_tokens for r in results),
            seconds=round(sum(r.seconds for r in results), 1),
        )


class EvalRun(BaseModel):
    """One results file: what ran, with which options, and how each task went."""

    model_config = ConfigDict(frozen=True)

    task_set: str
    label: str
    model: str
    options: EvalOptions
    started_at: datetime
    complete: bool
    """False if the run stopped early (quota used up, or interrupted)."""
    results: list[TaskResult]
    summary: EvalSummary


def task_prompt(task: EvalTask) -> str:
    return TASK_PROMPT.format(issue=task.issue)


async def suite_passes(root: Path, task: EvalTask) -> bool:
    """The harness's own run of the task's tests: the grade, whatever the agent said."""
    try:
        output = await RunTestsTool(root, TestCommand(task.argv())).run(RunTestsArgs())
    except ToolError:  # the runner is missing or timed out: not a pass
        return False
    status = parse_test_status(output)
    return status is not None and status.passed


def build_core(root: Path, task: EvalTask, client: ModelClient, options: EvalOptions) -> AgentCore:
    """An unattended agent for one task: every call allowed, no memory or skills."""
    from harness.cli import build_policy, build_registry

    registry = build_registry(root, TestCommand(task.argv()))
    return AgentCore(
        client=client,
        registry=registry,
        policy=build_policy(),
        approver=AutoApprover(True),
        max_steps=options.max_steps,
        context=ContextManager(budget_tokens=options.context_tokens),
        planner=Planner() if options.plan else None,
        checker=TestsCheck(registry) if options.check else None,
    )


async def run_one(
    task: EvalTask,
    task_set: TaskSet,
    client: ModelClient,
    options: EvalOptions,
    workdir: Path,
    trace_dir: Path | None = None,
) -> TaskResult:
    """Plant the bug in a fresh copy, let the agent work, then grade it.

    A model error ends the task (``stop`` is ``error:<type>``); other exceptions propagate.
    """
    root = prepare_workspace(task, task_set.repos_dir, workdir / task.id)
    protected = fingerprint(root, task.protected)
    core = build_core(root, task, client, options)
    prompt = task_prompt(task)
    trace = (
        TraceWriter(trace_dir, TraceHeader(task=prompt, model=client.name, repo=str(root)))
        if trace_dir is not None
        else None
    )
    last: Event | None = None

    async def consume() -> None:
        nonlocal last
        async for event in core.run_loop(prompt):
            if trace is not None:
                trace.write(event)
            last = event

    started = time.monotonic()
    timed_out = False
    try:
        await asyncio.wait_for(consume(), options.timeout)
    except TimeoutError:
        timed_out = True
    finally:
        if trace is not None:
            trace.close()
    seconds = round(time.monotonic() - started, 1)

    tests_passed = await suite_passes(root, task)
    after = fingerprint(root, task.protected)
    tampered = sorted(
        k for k in protected.keys() | after.keys() if protected.get(k) != after.get(k)
    )
    end = last
    if timed_out:
        stop, steps, usage = "timeout", 0, None
    elif isinstance(end, Done):
        stop, steps, usage = end.reason.value, end.steps, end.usage
    elif isinstance(end, Error):
        stop, steps, usage = f"error:{end.error_type}", end.steps, end.usage
    else:
        stop, steps, usage = "incomplete", 0, None
    return TaskResult(
        id=task.id,
        repo=task.repo,
        passed=tests_passed and not tampered,
        tests_passed=tests_passed,
        tampered=tampered,
        stop=stop,
        steps=steps,
        input_tokens=(usage.input_tokens or 0) if usage else 0,
        output_tokens=(usage.output_tokens or 0) if usage else 0,
        seconds=seconds,
        trace=trace.path.name if trace is not None and trace.path is not None else None,
    )


def stops_the_run(result: TaskResult) -> bool:
    """A used-up daily quota fails every later task too, so the run stops there."""
    return result.stop == "error:QuotaExhaustedError"


async def run_eval(
    task_set: TaskSet,
    client: ModelClient,
    options: EvalOptions,
    *,
    label: str,
    results_path: Path | None = None,
    trace_dir: Path | None = None,
    on_result: Callable[[TaskResult], None] | None = None,
    keep_workspaces: Path | None = None,
) -> EvalRun:
    """Run every task in order and return the results.

    The results file, if given, is rewritten after each task, so an interrupted run
    keeps what it finished. Workspaces go in a temporary folder that is deleted, unless
    ``keep_workspaces`` names a folder to keep them in.
    """
    started_at = datetime.now(UTC)
    results: list[TaskResult] = []
    workdir = keep_workspaces or Path(tempfile.mkdtemp(prefix="harness-eval-"))

    def snapshot(complete: bool) -> EvalRun:
        return EvalRun(
            task_set=task_set.name,
            label=label,
            model=client.name,
            options=options,
            started_at=started_at,
            complete=complete,
            results=list(results),
            summary=EvalSummary.of(results),
        )

    try:
        for task in task_set.tasks:
            result = await run_one(task, task_set, client, options, workdir, trace_dir)
            results.append(result)
            if on_result is not None:
                on_result(result)
            done = len(results) == len(task_set.tasks)
            if results_path is not None:
                save_run(snapshot(done), results_path)
            if stops_the_run(result):
                break
    finally:
        if keep_workspaces is None:
            shutil.rmtree(workdir, ignore_errors=True)
    return snapshot(len(results) == len(task_set.tasks))


def save_run(run: EvalRun, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_run(path: Path) -> EvalRun:
    return EvalRun.model_validate_json(path.read_text(encoding="utf-8"))
