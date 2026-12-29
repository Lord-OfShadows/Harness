"""Writing and reading run traces (D-43).

A trace is a JSONL file: a ``TraceHeader`` on the first line, then one event per line,
serialised by ``event_adapter``. Lines are flushed as they are written, so a run that
crashes still leaves a readable trace.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import IO, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness.agent.events import Event, event_adapter
from harness.errors import TraceError

TRACE_VERSION = 1
DEFAULT_TRACE_DIR = Path.home() / ".harness" / "traces"
SUFFIX = ".jsonl"


class TraceHeader(BaseModel):
    """What a trace is about. Events alone don't say which task or model ran."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["harness_trace"] = "harness_trace"
    version: int = TRACE_VERSION
    task: str
    model: str
    repo: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TraceWriter:
    """Appends one run's events to a new file in ``directory``.

    The file is created on the first event, named after its time and run id, so runs
    that never start leave nothing behind.
    """

    def __init__(self, directory: Path, header: TraceHeader) -> None:
        self.directory = directory
        self.header = header
        self.path: Path | None = None
        self._file: IO[str] | None = None

    def write(self, event: Event) -> None:
        if self._file is None:
            self._file = self._open(event.run_id)
        self._file.write(event_adapter.dump_json(event).decode("utf-8") + "\n")
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _open(self, run_id: str) -> IO[str]:
        self.directory.mkdir(parents=True, exist_ok=True)
        stamp = self.header.started_at.strftime("%Y%m%dT%H%M%SZ")
        self.path = self.directory / f"{stamp}-{run_id[:8]}{SUFFIX}"
        file = self.path.open("x", encoding="utf-8", newline="\n")
        file.write(self.header.model_dump_json() + "\n")
        return file


def read_trace(path: Path) -> tuple[TraceHeader, list[Event]]:
    """Parse a trace file.

    Raises:
        TraceError: if the file is missing, not a trace, from a newer version, or has a
            line that isn't a valid event (the message names the line number).
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise TraceError(f"cannot read trace {path}: {exc.strerror or exc}") from None
    except UnicodeDecodeError:
        raise TraceError(f"{path} is not a text file") from None
    if not lines:
        raise TraceError(f"{path} is empty")
    try:
        header = TraceHeader.model_validate_json(lines[0])
    except ValidationError:
        raise TraceError(f"{path} is not a Harness trace (bad header line)") from None
    if header.version > TRACE_VERSION:
        raise TraceError(
            f"{path} is trace version {header.version}; this Harness reads up to {TRACE_VERSION}"
        )
    events: list[Event] = []
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        try:
            events.append(event_adapter.validate_json(line))
        except ValidationError as exc:
            first = exc.errors(include_url=False)[0]["msg"]
            raise TraceError(f"{path}, line {number}: not a valid event ({first})") from None
    return header, events


def latest_trace(directory: Path) -> Path | None:
    """The newest trace in ``directory`` (names sort by time), or ``None``."""
    if not directory.is_dir():
        return None
    traces = sorted(directory.glob(f"*{SUFFIX}"))
    return traces[-1] if traces else None
