"""Tests for harness.tools.registry (ToolRegistry and Tool.spec)."""

import asyncio
import logging

import pytest
from pydantic import BaseModel, ConfigDict, Field

from harness.errors import ToolError
from harness.tools.registry import Tool, ToolRegistry
from harness.types import RAW_ARGUMENTS_KEY, ToolCall


class EchoArgs(BaseModel):
    """Echo arguments."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="What to echo.")
    times: int = 1


class EchoTool(Tool[EchoArgs]):
    name = "echo"
    description = "Repeat the text."
    args_model = EchoArgs

    async def run(self, args: EchoArgs) -> str:
        return args.text * args.times


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FailingTool(Tool[EmptyArgs]):
    """Raises whatever exception it was built with."""

    description = "Always fails."
    args_model = EmptyArgs

    def __init__(self, name: str, exc: BaseException) -> None:
        self.name = name
        self.exc = exc

    async def run(self, args: EmptyArgs) -> str:
        raise self.exc


class TitledArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str


class TitledTool(Tool[TitledArgs]):
    name = "titled"
    description = "Has a field called title."
    args_model = TitledArgs

    async def run(self, args: TitledArgs) -> str:
        return args.title


def registry(*tools: Tool[BaseModel]) -> ToolRegistry:
    reg = ToolRegistry()
    for tool in tools:
        reg.register(tool)
    return reg


def call(name: str = "echo", **arguments: object) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=arguments)


def test_register_then_get_returns_the_tool() -> None:
    echo = EchoTool()
    assert registry(echo).get("echo") is echo


def test_get_unknown_name_returns_none() -> None:
    assert registry(EchoTool()).get("nope") is None


def test_register_duplicate_name_raises_value_error() -> None:
    reg = registry(EchoTool())
    with pytest.raises(ValueError, match="echo"):
        reg.register(EchoTool())


def test_specs_returned_in_registration_order() -> None:
    reg = registry(FailingTool("zeta", ToolError("x")), EchoTool(), TitledTool())
    assert [s.name for s in reg.specs()] == ["zeta", "echo", "titled"]


def test_tool_spec_built_from_args_model_schema() -> None:
    spec = EchoTool().spec()
    assert spec.name == "echo"
    assert spec.description == "Repeat the text."
    assert spec.parameters == {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "What to echo."},
            "times": {"type": "integer", "default": 1},
        },
        "required": ["text"],
        "additionalProperties": False,
    }


def test_tool_spec_keeps_a_field_named_title() -> None:
    assert TitledTool().spec().parameters["properties"] == {"title": {"type": "string"}}


async def test_execute_runs_tool_and_returns_success_result() -> None:
    result = await registry(EchoTool()).execute(call(text="ab", times=2))
    assert result.output == "abab"
    assert result.is_error is False


async def test_execute_unknown_tool_returns_error_result_listing_available_tools() -> None:
    result = await registry(EchoTool(), TitledTool()).execute(call("nope"))
    assert result.is_error
    assert result.output == "unknown tool 'nope'; available tools: echo, titled"


async def test_execute_invalid_arguments_returns_error_result_with_validation_message() -> None:
    result = await registry(EchoTool()).execute(call(times="many", extra=1))
    assert result.is_error
    assert result.output.startswith("invalid arguments for echo: ")
    for part in ("text: Field required", "times:", "extra: Extra inputs are not permitted"):
        assert part in result.output
    assert "https://" not in result.output


async def test_execute_unparseable_json_arguments_say_so() -> None:
    result = await registry(EchoTool()).execute(call(**{RAW_ARGUMENTS_KEY: "{text: oops"}))
    assert result.is_error
    assert result.output == "arguments for echo were not valid JSON: {text: oops"


async def test_execute_tool_error_returns_error_result_with_its_message() -> None:
    result = await registry(FailingTool("boom", ToolError("no such file"))).execute(call("boom"))
    assert result.is_error
    assert result.output == "no such file"


async def test_execute_unexpected_exception_returns_short_internal_error_result() -> None:
    result = await registry(FailingTool("boom", KeyError("secret detail"))).execute(call("boom"))
    assert result.is_error
    assert result.output == "internal error in boom"


async def test_execute_unexpected_exception_logs_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR, logger="harness.tools.registry"):
        await registry(FailingTool("boom", KeyError("detail"))).execute(call("boom"))
    [record] = caplog.records
    assert record.exc_info is not None
    assert "boom" in record.getMessage()


async def test_execute_lets_cancelled_error_propagate() -> None:
    reg = registry(FailingTool("boom", asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await reg.execute(call("boom"))


async def test_execute_result_references_the_call() -> None:
    for reg_call in (call(text="x"), call("nope")):
        result = await registry(EchoTool()).execute(reg_call)
        assert (result.call_id, result.name) == ("c1", reg_call.name)
