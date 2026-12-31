"""Tests for harness.agent.loop."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict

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
from harness.agent.loop import (
    DEFAULT_MAX_ERRORS_IN_A_ROW,
    DEFAULT_MAX_STEPS,
    SYSTEM_PROMPT,
    AgentCore,
)
from harness.errors import QuotaExhaustedError, ToolError
from harness.models.fake import FakeModelClient
from harness.tools.permissions import PermissionPolicy, Verdict
from harness.tools.registry import Tool, ToolRegistry
from harness.types import Message, ModelResponse, StopReason, ToolCall, ToolResult, Usage

# --- test doubles ---------------------------------------------------------------------


class TextArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = ""


class RecordingTool(Tool[TextArgs]):
    """Returns ``out:<text>``, or raises ``ToolError`` when ``fails``. Records each run."""

    description = "test tool"
    args_model = TextArgs

    def __init__(self, name: str, *, fails: bool = False) -> None:
        self.name = name
        self.fails = fails
        self.runs: list[str] = []

    async def run(self, args: TextArgs) -> str:
        self.runs.append(args.text)
        if self.fails:
            raise ToolError(f"{self.name} failed")
        return f"out:{args.text}"


class RecordingApprover:
    def __init__(self, answer: bool) -> None:
        self.answer = answer
        self.asked: list[str] = []

    async def approve(self, call: ToolCall) -> bool:
        self.asked.append(call.name)
        return self.answer


class Setup:
    """A core with four tools: ``look`` (allow), ``write`` (ask), ``rm`` (deny) and
    ``broken`` (allow, always fails)."""

    def __init__(
        self,
        *replies: ModelResponse | Exception,
        approve: bool = True,
        **limits: int,
    ) -> None:
        self.look = RecordingTool("look")
        self.write = RecordingTool("write")
        self.rm = RecordingTool("rm")
        self.broken = RecordingTool("broken", fails=True)
        registry = ToolRegistry()
        for tool in (self.look, self.write, self.rm, self.broken):
            registry.register(tool)
        policy = PermissionPolicy(
            {"look": Verdict.ALLOW, "broken": Verdict.ALLOW, "rm": Verdict.DENY},
            default=Verdict.ASK,
        )
        self.client = FakeModelClient(list(replies))
        self.approver = RecordingApprover(approve)
        self.core = AgentCore(
            client=self.client,
            registry=registry,
            policy=policy,
            approver=self.approver,
            **limits,
        )

    async def run(self, task: str = "do it") -> list[Event]:
        return [event async for event in self.core.run_loop(task)]


USAGE = Usage(input_tokens=10, output_tokens=2)


def call(name: str, text: str = "", call_id: str | None = None) -> ToolCall:
    return ToolCall(id=call_id or f"id-{name}-{text}", name=name, arguments={"text": text})


def reply(text: str | None = None, *calls: ToolCall) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=text, tool_calls=calls),
        stop_reason=StopReason.TOOL_CALLS if calls else StopReason.END_TURN,
        usage=USAGE,
    )


def kinds(events: list[Event]) -> list[str]:
    return [event.type for event in events]


def finished(events: list[Event]) -> list[ToolFinished]:
    return [e for e in events if isinstance(e, ToolFinished)]


def last(events: list[Event]) -> Done | Error:
    end = events[-1]
    assert isinstance(end, Done | Error)
    return end


# --- constructor ----------------------------------------------------------------------


def test_defaults_match_architecture_doc() -> None:
    core = Setup().core
    assert core.max_steps == DEFAULT_MAX_STEPS == 20
    assert core.max_errors_in_a_row == DEFAULT_MAX_ERRORS_IN_A_ROW == 3
    assert core.system_prompt == SYSTEM_PROMPT


@pytest.mark.parametrize("limit", ["max_steps", "max_errors_in_a_row"])
@pytest.mark.parametrize("value", [0, -1])
def test_rejects_limits_below_one(limit: str, value: int) -> None:
    with pytest.raises(ValueError, match=limit):
        Setup(**{limit: value})


# --- run_loop -------------------------------------------------------------------------


async def test_final_answer_yields_step_started_model_text_then_done() -> None:
    events = await Setup(reply("all done")).run()
    assert kinds(events) == ["step_started", "model_text", "done"]
    done = last(events)
    assert isinstance(done, Done)
    assert (done.reason, done.steps, done.final_text) == (RunStopReason.FINISHED, 1, "all done")
    assert done.usage == USAGE


async def test_first_request_is_system_prompt_then_task_with_tool_specs() -> None:
    setup = Setup(reply("ok"))
    await setup.run("fix the bug")
    [(messages, tools)] = setup.client.calls
    assert [(m.role, m.content) for m in messages] == [
        ("system", SYSTEM_PROMPT),
        ("user", "fix the bug"),
    ]
    assert tools is not None
    assert [t.name for t in tools] == ["look", "write", "rm", "broken"]


async def test_tool_call_runs_and_result_is_sent_back_to_model() -> None:
    setup = Setup(reply("Let me look.", call("look", "a.py")), reply("found it"))
    events = await setup.run()
    assert kinds(events) == [
        "step_started",
        "model_text",
        "tool_call_requested",
        "tool_finished",
        "step_started",
        "model_text",
        "done",
    ]
    assert setup.look.runs == ["a.py"]
    [tool_event] = finished(events)
    assert tool_event.outcome == "ran"
    second_request = setup.client.calls[1][0]
    assert second_request[-1] == Message.from_tool_result(
        ToolResult(call_id="id-look-a.py", name="look", output="out:a.py")
    )
    total = last(events)
    assert isinstance(total, Done)
    assert total.usage == USAGE + USAGE
    assert total.steps == 2


async def test_reply_without_text_yields_no_model_text() -> None:
    events = await Setup(reply(None, call("look")), reply("done")).run()
    assert kinds(events)[:3] == ["step_started", "tool_call_requested", "tool_finished"]


async def test_every_tool_call_requested_gets_one_tool_finished() -> None:
    calls = [call("look", "1"), call("rm", "2"), call("write", "3"), call("nope", "4")]
    events = await Setup(reply(None, *calls), reply("done")).run()
    requested = [e.call_id for e in events if isinstance(e, ToolCallRequested)]
    settled = [e.result.call_id for e in finished(events)]
    assert requested == settled == [c.id for c in calls]


async def test_all_results_from_one_reply_are_in_history_before_next_model_call() -> None:
    setup = Setup(reply(None, call("look", "1"), call("broken", "2")), reply("done"))
    await setup.run()
    second_request = setup.client.calls[1][0]
    assert [m.role for m in second_request] == ["system", "user", "assistant", "tool", "tool"]
    assert [m.tool_call_id for m in second_request[3:]] == ["id-look-1", "id-broken-2"]


async def test_denied_call_is_not_run_and_result_contains_reason() -> None:
    setup = Setup(reply(None, call("rm", "x")), reply("ok"))
    events = await setup.run()
    assert setup.rm.runs == []
    assert setup.approver.asked == []
    [tool_event] = finished(events)
    assert tool_event.outcome == "denied"
    assert tool_event.result.is_error
    assert tool_event.result.output == "permission denied: rule for rm: deny"


async def test_ask_yields_permission_required_and_runs_when_approved() -> None:
    setup = Setup(reply(None, call("write", "x")), reply("ok"), approve=True)
    events = await setup.run()
    assert kinds(events)[1:4] == ["tool_call_requested", "permission_required", "tool_finished"]
    permission = events[2]
    assert isinstance(permission, PermissionRequired)
    assert permission.reason == "no rule for write; default is ask"
    assert setup.approver.asked == ["write"]
    assert setup.write.runs == ["x"]
    assert finished(events)[0].outcome == "ran"


async def test_ask_refused_by_approver_returns_error_result() -> None:
    setup = Setup(reply(None, call("write", "x")), reply("ok"), approve=False)
    events = await setup.run()
    assert setup.write.runs == []
    [tool_event] = finished(events)
    assert tool_event.outcome == "refused"
    assert tool_event.result.output == "the user refused this call"


async def test_unknown_tool_is_not_sent_to_approver_and_lists_real_tools() -> None:
    setup = Setup(reply(None, call("nope")), reply("ok"))
    events = await setup.run()
    assert setup.approver.asked == []
    assert "permission_required" not in kinds(events)
    [tool_event] = finished(events)
    assert tool_event.outcome == "failed"
    assert "available tools: look, write, rm, broken" in tool_event.result.output


async def test_failed_tool_has_outcome_failed() -> None:
    events = await Setup(reply(None, call("broken")), reply("ok")).run()
    [tool_event] = finished(events)
    assert (tool_event.outcome, tool_event.result.output) == ("failed", "broken failed")


async def test_stops_with_done_after_max_steps() -> None:
    replies = [reply(None, call("look", str(i))) for i in range(3)]
    setup = Setup(*replies, max_steps=3)
    events = await setup.run()
    done = last(events)
    assert isinstance(done, Done)
    assert (done.reason, done.steps) == (RunStopReason.MAX_STEPS, 3)
    assert kinds(events).count("step_started") == 3
    assert setup.client.remaining == 0


async def test_stops_with_done_after_max_errors_in_a_row() -> None:
    replies = [reply(None, call("broken", str(i))) for i in range(5)]
    setup = Setup(*replies, max_errors_in_a_row=3)
    events = await setup.run()
    done = last(events)
    assert isinstance(done, Done)
    assert (done.reason, done.steps) == (RunStopReason.TOO_MANY_ERRORS, 3)
    assert setup.client.remaining == 2


async def test_errors_within_one_reply_count_and_every_call_still_settles() -> None:
    errors = [call("broken", str(i)) for i in range(3)]
    events = await Setup(reply(None, *errors, call("rm", "x")), max_errors_in_a_row=3).run()
    assert len(finished(events)) == 4
    done = last(events)
    assert isinstance(done, Done)
    assert done.reason is RunStopReason.TOO_MANY_ERRORS


async def test_successful_result_resets_error_count() -> None:
    replies = [
        reply(None, call("broken", "1")),
        reply(None, call("broken", "2")),
        reply(None, call("look", "3")),
        reply(None, call("broken", "4")),
        reply(None, call("broken", "5")),
        reply("done"),
    ]
    done = last(await Setup(*replies, max_errors_in_a_row=3).run())
    assert isinstance(done, Done)
    assert done.reason is RunStopReason.FINISHED


async def test_model_error_yields_error_as_last_event() -> None:
    setup = Setup(reply(None, call("look")), QuotaExhaustedError("daily quota used up"))
    events = await setup.run()
    error = last(events)
    assert isinstance(error, Error)
    assert (error.error_type, error.message) == ("QuotaExhaustedError", "daily quota used up")
    assert (error.steps, error.usage) == (2, USAGE)


async def test_unexpected_exception_from_model_propagates() -> None:
    with pytest.raises(RuntimeError, match="bug"):
        await Setup(RuntimeError("bug")).run()


@pytest.mark.parametrize(
    "replies",
    [
        [reply("done")],
        [reply(None, call("look")), reply(None, call("look"))],
        [reply(None, call("broken"))] * 3,
        [QuotaExhaustedError("x")],
    ],
    ids=["finished", "max_steps", "too_many_errors", "model_error"],
)
async def test_exactly_one_terminal_event_and_it_is_last(
    replies: list[ModelResponse | Exception],
) -> None:
    events = await Setup(*replies, max_steps=2).run()
    terminal = [e for e in events if isinstance(e, Done | Error)]
    assert terminal == [events[-1]]
    assert len({e.run_id for e in events}) == 1
    steps = [e.step for e in events if isinstance(e, StepStarted)]
    assert steps == list(range(1, len(steps) + 1))


async def test_core_can_run_two_tasks_with_fresh_history() -> None:
    setup = Setup(reply("first"), reply("second"))
    first = await setup.run("task one")
    second = await setup.run("task two")
    second_request = setup.client.calls[1][0]
    assert [m.content for m in second_request] == [SYSTEM_PROMPT, "task two"]
    assert first[0].run_id != second[0].run_id


async def test_consumer_can_stop_early() -> None:
    setup = Setup(reply("Thinking.", call("look")), reply("done"))
    stream = setup.core.run_loop("task")
    events = []
    async for event in stream:
        events.append(event)
        if isinstance(event, ModelText):
            break
    await stream.aclose()
    assert kinds(events) == ["step_started", "model_text"]
    assert setup.look.runs == []


# --- context management ---------------------------------------------------------------


async def test_context_manager_clips_outputs_in_history_but_not_in_events() -> None:
    from harness.context.manager import ContextManager

    setup = Setup(reply(None, call("look", "x" * 5000)), reply("done"))
    setup.core.context = ContextManager(max_output_chars=500)
    events = await setup.run()
    (result,) = finished(events)
    assert len(result.result.output) > 5000
    seen = setup.client.calls[1][0][-1].content or ""
    assert len(seen) < 600 and "characters cut to save context" in seen


async def test_context_manager_trims_old_outputs_before_each_call() -> None:
    from harness.context.manager import TRIMMED_PREFIX, ContextManager

    big = "y" * 8_000
    setup = Setup(
        reply(None, call("look", big, "a")),
        reply(None, call("look", big, "b")),
        reply(None, call("look", big, "c")),
        reply("done"),
    )
    setup.core.context = ContextManager(budget_tokens=3_000, keep_recent_turns=1)
    await setup.run()
    last_request = setup.client.calls[-1][0]
    tool_contents = [m.content or "" for m in last_request if m.role == "tool"]
    assert tool_contents[0].startswith(TRIMMED_PREFIX)
    assert tool_contents[-1] == "out:" + big


async def test_context_manager_compacts_when_trimming_is_not_enough() -> None:
    from harness.agent.events import ContextCompacted
    from harness.context.compact import PROGRESS_HEADER
    from harness.context.manager import ContextManager

    big = "z" * 6_000
    setup = Setup(
        reply(None, call("look", big, "a")),
        reply("summary of a"),  # the compaction call
        reply("done"),
    )
    # Calls with big arguments stay large after trimming, so only compaction can help.
    setup.core.context = ContextManager(budget_tokens=1_000, keep_recent_turns=1)
    setup.core.context.recent_start = lambda history: len(history)  # type: ignore[method-assign]
    events = await setup.run()
    compacted = [e for e in events if isinstance(e, ContextCompacted)]
    assert len(compacted) == 1
    assert compacted[0].step == 2 and compacted[0].removed_messages == 2
    assert compacted[0].tokens_after < compacted[0].tokens_before
    final = setup.client.calls[-1][0]
    assert len(final) == 2 and PROGRESS_HEADER in (final[1].content or "")
    end = last(events)
    assert isinstance(end, Done) and end.usage == USAGE + USAGE + USAGE


async def test_failed_compaction_ends_the_run_with_error() -> None:
    from harness.context.manager import ContextManager

    setup = Setup(reply(None, call("look", "q" * 6_000, "a")), QuotaExhaustedError("out"))
    setup.core.context = ContextManager(budget_tokens=1_000, keep_recent_turns=1)
    setup.core.context.recent_start = lambda history: len(history)  # type: ignore[method-assign]
    events = await setup.run()
    end = last(events)
    assert isinstance(end, Error) and end.error_type == "QuotaExhaustedError"


# --- patterns -------------------------------------------------------------------------


async def test_planner_runs_first_and_its_plan_joins_the_task() -> None:
    from harness.agent.events import PlanCreated
    from harness.patterns.plan import PLAN_HEADER, Planner

    setup = Setup(reply("1. look\n2. answer"), reply("done"))
    setup.core.planner = Planner()
    events = await setup.run("find it")
    assert kinds(events)[:2] == ["plan_created", "step_started"]
    plan = events[0]
    assert isinstance(plan, PlanCreated) and plan.text == "1. look\n2. answer"
    assert setup.client.calls[0][1] is None  # no tools while planning
    task = setup.client.calls[1][0][1].content
    assert task == f"find it\n\n{PLAN_HEADER}\n1. look\n2. answer"
    end = last(events)
    assert isinstance(end, Done) and end.steps == 1 and end.usage == USAGE + USAGE


async def test_empty_plan_is_skipped() -> None:
    from harness.patterns.plan import Planner

    setup = Setup(reply(None), reply("done"))
    setup.core.planner = Planner()
    events = await setup.run("find it")
    assert kinds(events)[0] == "step_started"
    assert setup.client.calls[1][0][1].content == "find it"


async def test_failed_plan_ends_the_run_with_error_at_step_zero() -> None:
    from harness.patterns.plan import Planner

    setup = Setup(QuotaExhaustedError("out"))
    setup.core.planner = Planner()
    events = await setup.run()
    assert kinds(events) == ["error"]
    end = last(events)
    assert isinstance(end, Error) and end.steps == 0


class ScriptedCheck:
    name = "scripted"

    def __init__(self, *results: bool | Exception) -> None:
        self.results = list(results)
        self.seen: list[int] = []

    async def check(self, client: object, history: list[Message]) -> object:
        from harness.patterns.check import CheckResult

        self.seen.append(len(history))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return CheckResult(passed=result, report="FAIL: x" if not result else "ok")


async def test_failed_check_goes_back_to_the_model_until_it_passes() -> None:
    from harness.agent.events import CheckFinished

    setup = Setup(reply("done"), reply(None, call("look", "fix")), reply("fixed"))
    check = ScriptedCheck(False, True)
    setup.core.checker = check
    events = await setup.run()
    checks = [e for e in events if isinstance(e, CheckFinished)]
    assert [(c.attempt, c.passed, c.step) for c in checks] == [(1, False, 1), (2, True, 3)]
    feedback = setup.client.calls[1][0][-1]
    assert feedback.role == "user" and 'Self-check "scripted" failed' in (feedback.content or "")
    end = last(events)
    assert isinstance(end, Done) and end.reason is RunStopReason.FINISHED
    assert end.final_text == "fixed"


async def test_check_that_keeps_failing_stops_with_check_failed() -> None:
    setup = Setup(reply("done"), reply("done"), max_checks=2)
    setup.core.checker = ScriptedCheck(False, False)
    events = await setup.run()
    end = last(events)
    assert isinstance(end, Done) and end.reason is RunStopReason.CHECK_FAILED
    assert end.steps == 2


async def test_check_model_error_ends_the_run_with_error() -> None:
    setup = Setup(reply("done"))
    setup.core.checker = ScriptedCheck(QuotaExhaustedError("out"))
    end = last(await setup.run())
    assert isinstance(end, Error) and end.error_type == "QuotaExhaustedError"


def test_max_checks_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_checks"):
        Setup(max_checks=0)
