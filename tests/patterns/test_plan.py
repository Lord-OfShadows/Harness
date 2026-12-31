"""Tests for harness.patterns.plan."""

from __future__ import annotations

from harness.models.fake import FakeModelClient
from harness.patterns.plan import PLAN_HEADER, Planner, with_plan
from harness.types import Message, ModelResponse, StopReason, ToolSpec, Usage


def text(content: str | None) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=content),
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=50, output_tokens=10),
    )


async def test_planner_sends_the_system_prompt_tools_and_task_without_tools() -> None:
    client = FakeModelClient([text("  1. read\n2. fix  ")])
    specs = [ToolSpec(name="read_file", description="r"), ToolSpec(name="grep", description="g")]
    plan = await Planner().plan(client, "BASE PROMPT", "fix the bug", specs)
    assert plan.text == "1. read\n2. fix"
    assert plan.usage.input_tokens == 50
    (request, tools) = client.calls[0]
    assert tools is None
    system = request[0].content or ""
    assert system.startswith("BASE PROMPT\n\n# Planning")
    assert "read_file, grep" in system
    assert request[1] == Message(role="user", content="fix the bug")


async def test_planner_with_empty_reply_gives_empty_text() -> None:
    plan = await Planner().plan(FakeModelClient([text(None)]), "s", "t", [])
    assert plan.text == ""


def test_with_plan_appends_the_plan_under_a_header() -> None:
    assert with_plan("task", "1. x") == f"task\n\n{PLAN_HEADER}\n1. x"
