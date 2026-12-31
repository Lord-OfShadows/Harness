"""Events the agent core yields from ``AgentCore.run_loop`` (D-5, D-23, D-25 to D-30)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from harness.types import ToolResult, Usage


class _EventBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))


ToolOutcome = Literal["ran", "failed", "denied", "refused"]


class RunStopReason(StrEnum):
    FINISHED = "finished"
    MAX_STEPS = "max_steps"
    TOO_MANY_ERRORS = "too_many_errors"
    CHECK_FAILED = "check_failed"


class PlanCreated(_EventBase):
    """The plan written before step 1 (D-69)."""

    type: Literal["plan_created"] = "plan_created"
    text: str
    usage: Usage = Field(default_factory=Usage)


class StepStarted(_EventBase):
    type: Literal["step_started"] = "step_started"
    step: int = Field(ge=1)


class ModelText(_EventBase):
    type: Literal["model_text"] = "model_text"
    step: int = Field(ge=1)
    text: str
    usage: Usage = Field(default_factory=Usage)


class ToolCallRequested(_EventBase):
    type: Literal["tool_call_requested"] = "tool_call_requested"
    step: int = Field(ge=1)
    call_id: str
    name: str
    arguments: Mapping[str, Any] = Field(default_factory=dict)


class PermissionRequired(_EventBase):
    type: Literal["permission_required"] = "permission_required"
    step: int = Field(ge=1)
    call_id: str
    name: str
    reason: str


class ToolFinished(_EventBase):
    type: Literal["tool_finished"] = "tool_finished"
    step: int = Field(ge=1)
    result: ToolResult
    outcome: ToolOutcome


class ContextCompacted(_EventBase):
    """Older turns were summarised to fit the context budget (D-68)."""

    type: Literal["context_compacted"] = "context_compacted"
    step: int = Field(ge=1)
    removed_messages: int = Field(ge=1)
    tokens_before: int
    tokens_after: int
    usage: Usage


class CheckFinished(_EventBase):
    """A self-check ran after the model's final answer (D-70)."""

    type: Literal["check_finished"] = "check_finished"
    step: int = Field(ge=1)
    check: str
    attempt: int = Field(ge=1)
    passed: bool
    report: str
    usage: Usage = Field(default_factory=Usage)


class Done(_EventBase):
    type: Literal["done"] = "done"
    reason: RunStopReason
    steps: int = Field(ge=0)
    usage: Usage
    final_text: str | None = None


class Error(_EventBase):
    """The model call failed after retries."""

    type: Literal["error"] = "error"
    message: str
    error_type: str
    steps: int = Field(ge=0)
    usage: Usage


Event = Annotated[
    PlanCreated
    | StepStarted
    | ModelText
    | ToolCallRequested
    | PermissionRequired
    | ToolFinished
    | ContextCompacted
    | CheckFinished
    | Done
    | Error,
    Field(discriminator="type"),
]

event_adapter: TypeAdapter[Event] = TypeAdapter(Event)
