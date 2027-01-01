"""Runs the API started: their state, their events, and readers following them (D-83)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from harness.agent.events import Done, Error, Event
from harness.errors import HarnessError
from harness.types import Usage

log = logging.getLogger(__name__)


class RunRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str = Field(description="https URL of a public repository on an allowed host.")
    task: str = Field(min_length=1, max_length=4_000)
    plan: bool = False
    check: bool = False


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    FINISHED = "finished"
    """The agent finished (``Done``); see ``stop_reason`` for how."""
    FAILED = "failed"
    """The model failed (``Error``), the clone failed, or the run timed out."""


class RunInfo(BaseModel):
    """What ``GET /runs/{id}`` returns."""

    id: str
    status: RunStatus
    repo: str
    task: str
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    events: int = 0
    steps: int = 0
    stop_reason: str | None = None
    final_text: str | None = None
    error: str | None = None
    diff: str | None = None
    """``git diff`` of the agent's changes when the run ended; the clone itself is deleted."""
    usage: Usage = Field(default_factory=Usage)


class Run:
    """One run: its info, its events so far, and a condition readers wait on."""

    def __init__(self, request: RunRequest, owner: str) -> None:
        self.request = request
        self.owner = owner
        self.info = RunInfo(
            id=uuid.uuid4().hex,
            status=RunStatus.QUEUED,
            repo=request.repo,
            task=request.task,
            created_at=datetime.now(UTC),
        )
        self.events: list[Event] = []
        self.changed = asyncio.Condition()
        self.task: asyncio.Task[None] | None = None

    @property
    def id(self) -> str:
        return self.info.id

    @property
    def active(self) -> bool:
        return self.info.status in (RunStatus.QUEUED, RunStatus.RUNNING)

    def update(self, **fields: object) -> None:
        self.info = self.info.model_copy(update=fields)

    async def wait_past(self, index: int, timeout: float | None = None) -> None:
        """Wait until there is an event at ``index`` or the run has ended, at most
        ``timeout`` seconds (then return anyway)."""

        def ready() -> bool:
            return index < len(self.events) or not self.active

        async with self.changed:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(timeout):
                    await self.changed.wait_for(ready)

    async def follow(self, start: int = 0) -> AsyncIterator[tuple[int, Event]]:
        """Every event from index ``start`` on, then new ones as they come, until the run
        ends. Yields ``(index, event)``."""
        index = start
        while True:
            await self.wait_past(index)
            ended = not self.active
            for event in self.events[index:]:
                yield index, event
                index += 1
            if ended and index >= len(self.events):
                return


Executor = Callable[[Run], AsyncGenerator[Event]]
"""Produces a run's events: clones, builds the agent and yields ``run_loop``'s events.
Raises ``HarnessError`` with a message fit for the caller if the run can't start."""


class ServerBusy(Exception):
    pass


class RunManager:
    """Starts runs as background tasks and keeps the latest ``max_runs_kept``."""

    def __init__(
        self, execute: Executor, *, max_active: int, max_kept: int, timeout: float
    ) -> None:
        self.execute = execute
        self.max_active = max_active
        self.max_kept = max_kept
        self.timeout = timeout
        self._runs: OrderedDict[str, Run] = OrderedDict()

    def active_runs(self, owner: str | None = None) -> list[Run]:
        return [r for r in self._runs.values() if r.active and owner in (None, r.owner)]

    def get(self, run_id: str) -> Run | None:
        return self._runs.get(run_id)

    def start(self, request: RunRequest, owner: str) -> Run:
        """Create the run and start it in the background.

        Raises:
            ServerBusy: if ``max_active`` runs are already going.
        """
        if len(self.active_runs()) >= self.max_active:
            raise ServerBusy
        run = Run(request, owner)
        self._runs[run.id] = run
        self._forget_old()
        run.task = asyncio.create_task(self._work(run), name=f"run-{run.id[:8]}")
        return run

    async def _work(self, run: Run) -> None:
        run.update(status=RunStatus.RUNNING, started_at=datetime.now(UTC))
        status, error = RunStatus.FAILED, None
        try:
            async with asyncio.timeout(self.timeout):
                async with contextlib.aclosing(self.execute(run)) as events:
                    async for event in events:
                        await self._record(run, event)
                        if isinstance(event, Done):
                            status = RunStatus.FINISHED
                        elif isinstance(event, Error):
                            error = event.message
        except TimeoutError:
            error = f"the run took longer than {self.timeout:g} seconds"
        except HarnessError as exc:
            error = str(exc)
        except asyncio.CancelledError:
            error = "the server stopped the run"
            raise
        except Exception:
            log.exception("run %s crashed", run.id)
            error = "internal error"
        finally:
            async with run.changed:
                run.update(status=status, error=error, finished_at=datetime.now(UTC))
                run.changed.notify_all()

    async def _record(self, run: Run, event: Event) -> None:
        async with run.changed:
            run.events.append(event)
            fields: dict[str, object] = {"events": len(run.events)}
            if isinstance(event, Done):
                fields.update(
                    steps=event.steps,
                    stop_reason=event.reason.value,
                    final_text=event.final_text,
                    usage=event.usage,
                )
            elif isinstance(event, Error):
                fields.update(steps=event.steps, stop_reason="error", usage=event.usage)
            elif hasattr(event, "step"):
                fields["steps"] = event.step
            run.update(**fields)
            run.changed.notify_all()

    def _forget_old(self) -> None:
        while len(self._runs) > self.max_kept:
            oldest = next((r for r in self._runs.values() if not r.active), None)
            if oldest is None:
                return
            del self._runs[oldest.id]

    async def shutdown(self) -> None:
        """Cancel every active run and wait for them to clean up."""
        tasks = [r.task for r in self._runs.values() if r.task is not None and not r.task.done()]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
