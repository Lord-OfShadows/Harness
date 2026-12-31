"""Self-checks: when the model says it is done, the harness verifies the work (D-70)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from harness.context.budget import clip_text
from harness.models.base import ModelClient
from harness.tools.builtin.run_tests import parse_test_status
from harness.tools.registry import ToolRegistry
from harness.types import Message, ToolCall, Usage

DEFAULT_MAX_CHECKS = 3
FEEDBACK_REPORT_CHARS = 4_000

FEEDBACK = """\
Self-check "{name}" failed after your answer, so the task is not done yet:

{report}

Fix the problem, check it, then give your final answer again."""


class CheckResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    report: str
    usage: Usage = Field(default_factory=Usage)


class Checker(Protocol):
    """Verifies a finished run. ``history`` is the conversation so far (read-only)."""

    name: str

    async def check(self, client: ModelClient, history: Sequence[Message]) -> CheckResult:
        """Raises ``ModelError`` only if a model call it makes fails."""
        ...


class TestsCheck:
    """Runs the repository's tests through the registry's ``run_tests`` tool.

    The harness chose that command (D-41), and the user asked for checks, so it runs
    without asking.
    """

    __test__ = False
    name = "tests"

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    async def check(self, client: ModelClient, history: Sequence[Message]) -> CheckResult:
        result = await self.registry.execute(ToolCall(id="self-check", name="run_tests"))
        status = None if result.is_error else parse_test_status(result.output)
        return CheckResult(passed=status is not None and status.passed, report=result.output)


class AllChecks:
    """Runs several checks in order and stops at the first that fails."""

    def __init__(self, checks: Sequence[Checker]) -> None:
        if not checks:
            raise ValueError("AllChecks needs at least one check")
        self.checks = list(checks)
        self.name = "+".join(check.name for check in checks)

    async def check(self, client: ModelClient, history: Sequence[Message]) -> CheckResult:
        usage = Usage()
        reports = []
        for check in self.checks:
            result = await check.check(client, history)
            usage = usage + result.usage
            reports.append(f"[{check.name}] {result.report}")
            if not result.passed:
                return CheckResult(passed=False, report="\n\n".join(reports), usage=usage)
        return CheckResult(passed=True, report="\n\n".join(reports), usage=usage)


def feedback(name: str, report: str) -> str:
    """The user message that sends a failed check back to the model."""
    return FEEDBACK.format(name=name, report=clip_text(report, FEEDBACK_REPORT_CHARS))
