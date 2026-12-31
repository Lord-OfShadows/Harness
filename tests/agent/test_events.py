"""Tests for harness.agent.events."""

from datetime import UTC, datetime, timedelta
from typing import get_args

import pytest
from pydantic import BaseModel, ValidationError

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
    event_adapter,
)
from harness.types import ToolResult, Usage

ALL_EVENT_CLASSES: set[type[BaseModel]] = {
    PlanCreated,
    StepStarted,
    ModelText,
    ToolCallRequested,
    PermissionRequired,
    ToolFinished,
    ContextCompacted,
    CheckFinished,
    Done,
    Error,
}

AT = datetime(2026, 12, 20, 9, 0, tzinfo=UTC)
USAGE = Usage(input_tokens=10, output_tokens=5)

ONE_OF_EACH = [
    PlanCreated(run_id="r1", at=AT, text="1. read\n2. fix", usage=USAGE),
    StepStarted(run_id="r1", at=AT, step=1),
    ModelText(run_id="r1", at=AT, step=1, text="Reading the file.", usage=USAGE),
    ToolCallRequested(
        run_id="r1", at=AT, step=1, call_id="c1", name="read_file", arguments={"path": "a.py"}
    ),
    PermissionRequired(run_id="r1", at=AT, step=1, call_id="c1", name="read_file", reason="ask"),
    ToolFinished(
        run_id="r1",
        at=AT,
        step=1,
        result=ToolResult(call_id="c1", name="read_file", output="print(1)"),
        outcome="ran",
    ),
    ContextCompacted(
        run_id="r1",
        at=AT,
        step=2,
        removed_messages=4,
        tokens_before=60_000,
        tokens_after=9_000,
        usage=USAGE,
    ),
    CheckFinished(run_id="r1", at=AT, step=2, check="tests", attempt=1, passed=True, report="ok"),
    Done(run_id="r1", at=AT, reason=RunStopReason.FINISHED, steps=2, usage=USAGE, final_text="ok"),
    Error(
        run_id="r1", at=AT, message="quota", error_type="QuotaExhaustedError", steps=1, usage=USAGE
    ),
]


def test_every_event_class_is_part_of_event_union() -> None:
    union = get_args(Event)[0]
    assert set(get_args(union)) == ALL_EVENT_CLASSES


def test_one_of_each_covers_every_event_class() -> None:
    assert {type(e) for e in ONE_OF_EACH} == ALL_EVENT_CLASSES


def test_every_event_has_a_distinct_type_value() -> None:
    values = [cls.model_fields["type"].default for cls in ALL_EVENT_CLASSES]
    assert len(set(values)) == len(ALL_EVENT_CLASSES)


def test_event_adapter_parses_json_into_class_named_by_type() -> None:
    event = event_adapter.validate_json('{"type": "step_started", "run_id": "r1", "step": 1}')
    assert isinstance(event, StepStarted)
    assert event.step == 1


def test_event_adapter_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError):
        event_adapter.validate_json('{"type": "nope", "run_id": "r1"}')


@pytest.mark.parametrize("event", ONE_OF_EACH, ids=lambda e: type(e).__name__)
def test_events_round_trip_through_json(event: Event) -> None:
    assert event_adapter.validate_json(event_adapter.dump_json(event)) == event


def test_events_are_immutable_if_frozen_chosen() -> None:
    event = StepStarted(run_id="r1", step=1)
    with pytest.raises(ValidationError):
        event.step = 2  # type: ignore[misc]


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        StepStarted(run_id="r1", step=1, stpe=2)  # type: ignore[call-arg]


@pytest.mark.parametrize("step", [0, -1])
def test_step_below_one_is_rejected(step: int) -> None:
    with pytest.raises(ValidationError):
        StepStarted(run_id="r1", step=step)


def test_negative_steps_in_done_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Done(run_id="r1", reason=RunStopReason.FINISHED, steps=-1, usage=USAGE)


def test_unknown_outcome_is_rejected() -> None:
    result = ToolResult(call_id="c1", name="read_file", output="")
    with pytest.raises(ValidationError):
        ToolFinished(run_id="r1", step=1, result=result, outcome="skipped")


def test_at_defaults_to_now_in_utc() -> None:
    before = datetime.now(UTC)
    event = StepStarted(run_id="r1", step=1)
    assert event.at.utcoffset() == timedelta(0)
    assert before <= event.at <= datetime.now(UTC)


def test_stop_reason_serializes_as_plain_string() -> None:
    done = Done(run_id="r1", reason=RunStopReason.MAX_STEPS, steps=20, usage=USAGE)
    assert done.model_dump(mode="json")["reason"] == "max_steps"
