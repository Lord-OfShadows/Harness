import asyncio
from collections.abc import AsyncGenerator

import pytest

from harness.agent.events import Done, Error, Event, RunStopReason, StepStarted
from harness.api.runs import Run, RunManager, RunRequest, RunStatus, ServerBusy
from harness.errors import HarnessError
from harness.types import Usage

REQUEST = RunRequest(repo="https://github.com/o/r", task="fix it")
USAGE = Usage(input_tokens=5, output_tokens=1)


def done(steps: int = 1) -> Done:
    return Done(
        run_id="r", reason=RunStopReason.FINISHED, steps=steps, usage=USAGE, final_text="fixed"
    )


async def two_steps(run: Run) -> AsyncGenerator[Event]:
    yield StepStarted(run_id="r", step=1)
    yield StepStarted(run_id="r", step=2)
    yield done(2)


async def finish(run: Run) -> None:
    assert run.task is not None
    await run.task


def manager(execute=two_steps, **kwargs: float) -> RunManager:  # type: ignore[no-untyped-def]
    options = {"max_active": 2, "max_kept": 10, "timeout": 5.0, **kwargs}
    return RunManager(execute, **options)  # type: ignore[arg-type]


async def test_finished_run_records_events_and_done_fields() -> None:
    run = manager().start(REQUEST, "owner")
    await finish(run)
    assert run.info.status is RunStatus.FINISHED
    assert [e.type for e in run.events] == ["step_started", "step_started", "done"]
    assert (run.info.steps, run.info.events, run.info.stop_reason) == (2, 3, "finished")
    assert run.info.final_text == "fixed"
    assert run.info.usage == USAGE
    assert run.info.started_at is not None and run.info.finished_at is not None


async def test_error_event_makes_the_run_failed() -> None:
    async def fails(run: Run) -> AsyncGenerator[Event]:
        yield Error(
            run_id="r", message="quota", error_type="QuotaExhaustedError", steps=1, usage=USAGE
        )

    run = manager(fails).start(REQUEST, "owner")
    await finish(run)
    assert run.info.status is RunStatus.FAILED
    assert (run.info.error, run.info.stop_reason) == ("quota", "error")


async def test_harness_error_message_is_reported() -> None:
    async def cannot_clone(run: Run) -> AsyncGenerator[Event]:
        raise HarnessError("git clone failed: not found")
        yield done()

    run = manager(cannot_clone).start(REQUEST, "owner")
    await finish(run)
    assert run.info.status is RunStatus.FAILED
    assert run.info.error == "git clone failed: not found"


async def test_unexpected_exception_is_hidden_as_internal_error() -> None:
    async def crashes(run: Run) -> AsyncGenerator[Event]:
        raise RuntimeError("secret detail")
        yield done()

    run = manager(crashes).start(REQUEST, "owner")
    await finish(run)
    assert run.info.error == "internal error"


async def test_timeout_fails_the_run_and_closes_the_executor() -> None:
    closed = asyncio.Event()

    async def hangs(run: Run) -> AsyncGenerator[Event]:
        try:
            yield StepStarted(run_id="r", step=1)
            await asyncio.sleep(60)
            yield done()
        finally:
            closed.set()

    run = manager(hangs, timeout=0.1).start(REQUEST, "owner")
    await finish(run)
    assert run.info.status is RunStatus.FAILED
    assert "longer than 0.1 seconds" in (run.info.error or "")
    assert closed.is_set()


async def test_follow_replays_then_waits_for_new_events() -> None:
    gate = asyncio.Event()

    async def gated(run: Run) -> AsyncGenerator[Event]:
        yield StepStarted(run_id="r", step=1)
        await gate.wait()
        yield done()

    run = manager(gated).start(REQUEST, "owner")
    seen: list[int] = []

    async def read() -> None:
        async for index, _ in run.follow():
            seen.append(index)

    reader = asyncio.create_task(read())
    await asyncio.sleep(0.05)
    assert seen == [0]
    gate.set()
    await asyncio.wait_for(reader, 2)
    assert seen == [0, 1]
    assert [i async for i, _ in run.follow(1)] == [1]  # replay from an index


async def test_start_refuses_past_max_active() -> None:
    gate = asyncio.Event()

    async def waits(run: Run) -> AsyncGenerator[Event]:
        await gate.wait()
        yield done()

    runs = manager(waits, max_active=1)
    first = runs.start(REQUEST, "a")
    with pytest.raises(ServerBusy):
        runs.start(REQUEST, "b")
    assert runs.active_runs("a") == [first]
    assert runs.active_runs("b") == []
    gate.set()
    await finish(first)
    await finish(runs.start(REQUEST, "b"))


async def test_oldest_finished_runs_are_forgotten() -> None:
    runs = manager(max_kept=2)
    ids = []
    for _ in range(3):
        run = runs.start(REQUEST, "owner")
        await finish(run)
        ids.append(run.id)
    assert runs.get(ids[0]) is None
    assert runs.get(ids[1]) is not None and runs.get(ids[2]) is not None


async def test_shutdown_cancels_active_runs() -> None:
    async def hangs(run: Run) -> AsyncGenerator[Event]:
        await asyncio.sleep(60)
        yield done()

    runs = manager(hangs)
    run = runs.start(REQUEST, "owner")
    await asyncio.sleep(0)
    await runs.shutdown()
    assert run.info.status is RunStatus.FAILED
    assert run.info.error == "the server stopped the run"
