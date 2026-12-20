"""Provider-neutral core types. Adapters translate to and from them (D-1)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["system", "user", "assistant", "tool"]

RAW_ARGUMENTS_KEY = "_raw_arguments"
"""Key an adapter stores unparseable tool arguments under; args models reject it."""


class _Frozen(BaseModel):
    """Immutable (collections are tuples and read-only ``Mapping``s); unknown fields are an
    error.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


class ToolCall(_Frozen):
    """A tool call requested by the model. ``provider_data`` is adapter-only (D-1)."""

    id: str
    name: str
    arguments: Mapping[str, Any] = Field(default_factory=dict)
    provider_data: Mapping[str, Any] = Field(default_factory=dict)


class ToolResult(_Frozen):
    """The outcome of one ToolCall. Failures have ``is_error=True`` (D-8)."""

    call_id: str
    name: str
    output: str
    is_error: bool = False


class ToolSpec(_Frozen):
    """A tool the model may call; ``parameters`` is a JSON Schema object."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    description: str
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class Usage(_Frozen):
    """Token counts for a call or a run. ``None`` means not reported."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None

    @property
    def total_tokens(self) -> int | None:
        """Sum of the known counts, or ``None`` if none is known."""
        known = [
            n
            for n in (self.input_tokens, self.output_tokens, self.thinking_tokens)
            if n is not None
        ]
        return sum(known) if known else None

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=_add_optional(self.input_tokens, other.input_tokens),
            output_tokens=_add_optional(self.output_tokens, other.output_tokens),
            thinking_tokens=_add_optional(self.thinking_tokens, other.thinking_tokens),
        )


def _add_optional(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return a + b


class Message(_Frozen):
    """One entry in the conversation history. ``provider_data`` is adapter-only (D-1)."""

    role: Role
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False
    provider_data: Mapping[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_role_fields(self) -> Self:
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages can have tool_calls")
        if self.role == "tool":
            if self.tool_call_id is None or self.name is None:
                raise ValueError("tool messages need tool_call_id and name")
        elif self.tool_call_id is not None or self.name is not None or self.is_error:
            raise ValueError("tool_call_id, name and is_error are only for tool messages")
        if self.role in ("system", "user") and not self.content:
            raise ValueError(f"{self.role} messages need content")
        return self

    @classmethod
    def from_tool_result(cls, result: ToolResult) -> Message:
        """The tool message that reports ``result`` back to the model."""
        return cls(
            role="tool",
            content=result.output,
            tool_call_id=result.call_id,
            name=result.name,
            is_error=result.is_error,
        )


class StopReason(StrEnum):
    """Why the model stopped, mapped from each provider's value."""

    END_TURN = "end_turn"
    TOOL_CALLS = "tool_calls"
    MAX_TOKENS = "max_tokens"
    BLOCKED = "blocked"
    OTHER = "other"


class ModelResponse(_Frozen):
    """The result of one ``generate`` call. ``raw`` is excluded from serialisation."""

    message: Message
    stop_reason: StopReason
    usage: Usage = Field(default_factory=Usage)
    raw: Any = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def _check_assistant(self) -> Self:
        if self.message.role != "assistant":
            raise ValueError("a ModelResponse message must have role 'assistant'")
        return self

    @property
    def text(self) -> str | None:
        """The reply's text, if any."""
        return self.message.content

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        """The tool calls in the reply (empty if it is a final answer)."""
        return self.message.tool_calls
