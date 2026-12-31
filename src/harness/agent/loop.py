"""The agent core: reason -> act -> observe until the task is done (D-5, D-23, D-24, D-35)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator, AsyncIterator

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
from harness.context.budget import estimate_history
from harness.context.manager import ContextManager
from harness.errors import ModelError
from harness.models.base import ModelClient
from harness.patterns.check import DEFAULT_MAX_CHECKS, Checker, feedback
from harness.patterns.plan import Planner, with_plan
from harness.tools.permissions import Approver, PermissionPolicy, Verdict
from harness.tools.registry import ToolRegistry
from harness.types import Message, ToolCall, ToolResult, Usage

DEFAULT_MAX_STEPS = 20
DEFAULT_MAX_ERRORS_IN_A_ROW = 3

SYSTEM_PROMPT = """\
You are a coding agent working in a software repository. Use the tools to look at \
the code before you answer; do not guess file contents.

- Paths are relative to the repository root.
- Read a file before you edit it, and run the tests after changing code.
- If a tool returns an error, read it and change your approach instead of repeating \
the same call.
- When you are done, reply with your final answer and no tool calls. Be concise."""


class AgentCore:
    """Runs tasks with one model client, tool registry, policy and approver.

    Keeps no per-run state, so one core can run several tasks one after another.

    Raises:
        ValueError: if ``max_steps`` or ``max_errors_in_a_row`` is below 1.
    """

    def __init__(
        self,
        *,
        client: ModelClient,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        approver: Approver,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_errors_in_a_row: int = DEFAULT_MAX_ERRORS_IN_A_ROW,
        system_prompt: str = SYSTEM_PROMPT,
        context: ContextManager | None = None,
        planner: Planner | None = None,
        checker: Checker | None = None,
        max_checks: int = DEFAULT_MAX_CHECKS,
    ) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {max_steps}")
        if max_errors_in_a_row < 1:
            raise ValueError(f"max_errors_in_a_row must be at least 1, got {max_errors_in_a_row}")
        if max_checks < 1:
            raise ValueError(f"max_checks must be at least 1, got {max_checks}")
        self.client = client
        self.registry = registry
        self.policy = policy
        self.approver = approver
        self.max_steps = max_steps
        self.max_errors_in_a_row = max_errors_in_a_row
        self.system_prompt = system_prompt
        self.context = context
        self.planner = planner
        self.checker = checker
        self.max_checks = max_checks

    async def run_loop(self, task: str) -> AsyncGenerator[Event, None]:
        """Run the agent on ``task`` and yield its events.

        Contract:
            - Never prints or reads input; all output is the events.
            - Exactly one ``Done`` or ``Error``, always the last event (D-23).
            - Every ``ToolCallRequested`` gets exactly one ``ToolFinished``.
            - All results of one reply are in the history before the next model call.
            - A ``ModelError`` ends the run with ``Error``; other exceptions propagate.
            - With a ``planner``, one call before step 1 writes a plan (``PlanCreated``),
              which is appended to the task.
            - With a ``checker``, each final answer is checked (``CheckFinished``); a
              failure goes back to the model as a user message, up to ``max_checks``
              checks, after which the run ends with ``CHECK_FAILED``.
            - With a ``context`` manager, long tool outputs are clipped in the history
              (not in the events), and old outputs are trimmed when the history is over
              its budget; if that isn't enough, older turns are summarised
              (``ContextCompacted``).
        """
        run_id = uuid.uuid4().hex
        specs = self.registry.specs()
        total = Usage()
        errors_in_a_row = 0
        checks = 0
        if self.planner is not None:
            try:
                plan = await self.planner.plan(self.client, self.system_prompt, task, specs)
            except ModelError as exc:
                yield _error(run_id, exc, 0, total)
                return
            total = total + plan.usage
            if plan.text:
                yield PlanCreated(run_id=run_id, text=plan.text, usage=plan.usage)
                task = with_plan(task, plan.text)
        history = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=task),
        ]

        for step in range(1, self.max_steps + 1):
            yield StepStarted(run_id=run_id, step=step)
            try:
                if self.context is not None:
                    history = self.context.trim(history)
                    if self.context.over_budget(history):
                        before = estimate_history(history)
                        compaction = await self.context.compact(history, self.client)
                        if compaction is not None:
                            history = compaction.history
                            total = total + compaction.usage
                            yield ContextCompacted(
                                run_id=run_id,
                                step=step,
                                removed_messages=compaction.removed,
                                tokens_before=before,
                                tokens_after=estimate_history(history),
                                usage=compaction.usage,
                            )
                response = await self.client.generate(history, specs)
            except ModelError as exc:
                yield _error(run_id, exc, step, total)
                return
            total = total + response.usage
            history.append(response.message)
            if response.text:
                yield ModelText(run_id=run_id, step=step, text=response.text, usage=response.usage)

            if not response.tool_calls:
                reason = RunStopReason.FINISHED
                if self.checker is not None:
                    checks += 1
                    try:
                        result = await self.checker.check(self.client, list(history))
                    except ModelError as exc:
                        yield _error(run_id, exc, step, total)
                        return
                    total = total + result.usage
                    yield CheckFinished(
                        run_id=run_id,
                        step=step,
                        check=self.checker.name,
                        attempt=checks,
                        passed=result.passed,
                        report=result.report,
                        usage=result.usage,
                    )
                    if not result.passed:
                        if checks < self.max_checks:
                            report = feedback(self.checker.name, result.report)
                            history.append(Message(role="user", content=report))
                            continue
                        reason = RunStopReason.CHECK_FAILED
                yield Done(
                    run_id=run_id,
                    reason=reason,
                    steps=step,
                    usage=total,
                    final_text=response.text,
                )
                return

            for call in response.tool_calls:
                async for event in self._settle(call, run_id, step):
                    yield event
                    if isinstance(event, ToolFinished):
                        history.append(Message.from_tool_result(self._for_history(event.result)))
                        errors_in_a_row = errors_in_a_row + 1 if event.result.is_error else 0

            if errors_in_a_row >= self.max_errors_in_a_row:
                yield Done(
                    run_id=run_id,
                    reason=RunStopReason.TOO_MANY_ERRORS,
                    steps=step,
                    usage=total,
                )
                return

        yield Done(run_id=run_id, reason=RunStopReason.MAX_STEPS, steps=self.max_steps, usage=total)

    async def _settle(self, call: ToolCall, run_id: str, step: int) -> AsyncIterator[Event]:
        """Yield the events for one tool call, ending with its ``ToolFinished``."""
        yield ToolCallRequested(
            run_id=run_id, step=step, call_id=call.id, name=call.name, arguments=call.arguments
        )
        result: ToolResult
        outcome: ToolOutcome
        if self.registry.get(call.name) is None:
            # No point asking the user about a tool that doesn't exist: the registry's
            # error lists the real ones.
            result, outcome = await self._run(call)
        else:
            decision = self.policy.decide(call)
            if decision.verdict is Verdict.DENY:
                result = _refusal(call, f"permission denied: {decision.reason}")
                outcome = "denied"
            elif decision.verdict is Verdict.ASK:
                yield PermissionRequired(
                    run_id=run_id,
                    step=step,
                    call_id=call.id,
                    name=call.name,
                    reason=decision.reason,
                )
                if await self.approver.approve(call):
                    result, outcome = await self._run(call)
                else:
                    result = _refusal(call, "the user refused this call")
                    outcome = "refused"
            else:
                result, outcome = await self._run(call)
        yield ToolFinished(run_id=run_id, step=step, result=result, outcome=outcome)

    def _for_history(self, result: ToolResult) -> ToolResult:
        """What the model sees of a result; ``ToolFinished`` (and so the trace) keeps it all."""
        return self.context.clip(result) if self.context is not None else result

    async def _run(self, call: ToolCall) -> tuple[ToolResult, ToolOutcome]:
        result = await self.registry.execute(call)
        return result, "failed" if result.is_error else "ran"


def _refusal(call: ToolCall, message: str) -> ToolResult:
    return ToolResult(call_id=call.id, name=call.name, output=message, is_error=True)


def _error(run_id: str, exc: ModelError, steps: int, usage: Usage) -> Error:
    return Error(
        run_id=run_id, message=str(exc), error_type=type(exc).__name__, steps=steps, usage=usage
    )
