"""Tests for harness.tracing.trace."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from harness.agent.events import Done, Event, ModelText, RunStopReason, StepStarted
from harness.errors import TraceError
from harness.tracing.trace import (
    TRACE_VERSION,
    TraceHeader,
    TraceWriter,
    latest_trace,
    read_trace,
)
from harness.types import Usage

HEADER = TraceHeader(
    task="fix the bug",
    model="fake",
    repo="/repo",
    started_at=datetime(2026, 12, 29, 10, 30, 0, tzinfo=UTC),
)
EVENTS: list[Event] = [
    StepStarted(run_id="abcdef123456", step=1),
    ModelText(run_id="abcdef123456", step=1, text="done", usage=Usage(input_tokens=3)),
    Done(
        run_id="abcdef123456",
        reason=RunStopReason.FINISHED,
        steps=1,
        usage=Usage(),
        final_text="done",
    ),
]


def write(directory: Path, events: list[Event] = EVENTS) -> Path:
    with TraceWriter(directory, HEADER) as writer:
        for event in events:
            writer.write(event)
    assert writer.path is not None
    return writer.path


def test_round_trip_returns_header_and_events(tmp_path: Path) -> None:
    path = write(tmp_path / "traces")
    assert read_trace(path) == (HEADER, EVENTS)


def test_file_is_named_by_time_and_run_id_and_is_one_json_object_per_line(
    tmp_path: Path,
) -> None:
    path = write(tmp_path)
    assert path.name == "20261229T103000Z-abcdef12.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + len(EVENTS)
    header = json.loads(lines[0])
    assert (header["kind"], header["version"]) == ("harness_trace", TRACE_VERSION)
    assert [json.loads(line)["type"] for line in lines[1:]] == [
        "step_started",
        "model_text",
        "done",
    ]


def test_no_file_until_the_first_event(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path / "traces", HEADER)
    writer.close()
    assert writer.path is None
    assert not (tmp_path / "traces").exists()


def test_each_event_is_on_disk_before_the_run_ends(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path, HEADER)
    writer.write(EVENTS[0])
    assert writer.path is not None
    assert read_trace(writer.path) == (HEADER, EVENTS[:1])
    writer.close()


def test_latest_trace_picks_the_newest_name(tmp_path: Path) -> None:
    assert latest_trace(tmp_path / "missing") is None
    assert latest_trace(tmp_path) is None
    for name in ("20261228T000000Z-a.jsonl", "20261229T000000Z-b.jsonl", "notes.txt"):
        (tmp_path / name).write_text("", encoding="utf-8")
    assert latest_trace(tmp_path) == tmp_path / "20261229T000000Z-b.jsonl"


def test_read_missing_or_empty_file_is_a_trace_error(tmp_path: Path) -> None:
    with pytest.raises(TraceError, match="cannot read"):
        read_trace(tmp_path / "nope.jsonl")
    (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(TraceError, match="empty"):
        read_trace(tmp_path / "empty.jsonl")


def test_read_rejects_non_trace_and_newer_version(tmp_path: Path) -> None:
    other = tmp_path / "other.jsonl"
    other.write_text('{"hello": 1}\n', encoding="utf-8")
    with pytest.raises(TraceError, match="not a Harness trace"):
        read_trace(other)
    newer = tmp_path / "newer.jsonl"
    data = HEADER.model_dump(mode="json") | {"version": TRACE_VERSION + 1}
    newer.write_text(json.dumps(data) + "\n", encoding="utf-8")
    with pytest.raises(TraceError, match="version"):
        read_trace(newer)


def test_read_names_the_bad_line(tmp_path: Path) -> None:
    path = write(tmp_path)
    with path.open("a", encoding="utf-8") as file:
        file.write('{"type": "no_such_event"}\n')
    with pytest.raises(TraceError, match="line 5"):
        read_trace(path)
