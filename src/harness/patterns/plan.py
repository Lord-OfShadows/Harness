"""Plan-then-execute: one model call writes a plan before the loop starts (D-69)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from harness.models.base import ModelClient
from harness.types import Message, ToolSpec, Usage

PLAN_HEADER = "# Your plan (written before you started; adjust it if the code says otherwise)"

PLAN_INSTRUCTIONS = """\
# Planning

Before starting, write a plan for the task below. You cannot call tools now; later you \
will have these: {tools}.

Write 3 to 7 short numbered steps: what to look at first, what to change, and how to \
check it (for example which tests to run). Name files only if the task names them. No \
code, no preamble."""


class Plan(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    usage: Usage = Field(default_factory=Usage)


class Planner:
    """Asks the model for a plan, with the run's system prompt and the tool names."""

    async def plan(
        self, client: ModelClient, system_prompt: str, task: str, specs: Sequence[ToolSpec]
    ) -> Plan:
        """Return the plan (``text`` may be empty if the model wrote nothing).

        Raises:
            ModelError: if the call fails after the client's retries.
        """
        tools = ", ".join(spec.name for spec in specs) or "none"
        request = [
            Message(
                role="system",
                content=f"{system_prompt}\n\n{PLAN_INSTRUCTIONS.format(tools=tools)}",
            ),
            Message(role="user", content=task),
        ]
        response = await client.generate(request)
        return Plan(text=(response.text or "").strip(), usage=response.usage)


def with_plan(task: str, plan: str) -> str:
    """The task message the loop starts from once there is a plan."""
    return f"{task}\n\n{PLAN_HEADER}\n{plan}"
