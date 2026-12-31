"""Tests for harness.patterns.check."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from pydantic import BaseModel, ConfigDict

from harness.errors import ToolError
from harness.models.base import ModelClient
from harness.models.fake import FakeModelClient
from harness.patterns.check import (
    FEEDBACK_REPORT_CHARS,
    AllChecks,
    CheckResult,
    TestsCheck,
    feedback,
)
from harness.tools.registry import Tool, ToolRegistry
from harness.types import Message, Usage


class TargetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = ""


class FakeRunTests(Tool[TargetArgs]):
    name = "run_tests"
    description = "fake"
    args_model = TargetArgs

    def __init__(self, output: str | None) -> None:
        self.output = output

    async def run(self, args: TargetArgs) -> str:
        if self.output is None:
            raise ToolError("go is not installed")
        return self.output


def registry_with(output: str | None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(FakeRunTests(output))
    return registry


PASSED = "$ go test ./...\nexit code 0 (passed)\n\nok  gfs 0.1s"
FAILED = "$ go test ./...\nexit code 1 (failed)\n\nFAIL gfs 0.1s"


@pytest.mark.parametrize(
    ("output", "passed"),
    [(PASSED, True), (FAILED, False), ("not a test result", False), (None, False)],
)
async def test_tests_check_reads_the_run_tests_status(output: str | None, passed: bool) -> None:
    result = await TestsCheck(registry_with(output)).check(FakeModelClient([]), [])
    assert result.passed is passed
    if output is None:
        assert "not installed" in result.report


class Fixed:
    def __init__(self, name: str, passed: bool) -> None:
        self.name = name
        self.passed = passed
        self.ran = False

    async def check(self, client: ModelClient, history: Sequence[Message]) -> CheckResult:
        self.ran = True
        return CheckResult(
            passed=self.passed, report=f"{self.name} report", usage=Usage(input_tokens=1)
        )


async def test_all_checks_stops_at_the_first_failure() -> None:
    first, second, third = Fixed("a", True), Fixed("b", False), Fixed("c", True)
    checks = AllChecks([first, second, third])
    assert checks.name == "a+b+c"
    result = await checks.check(FakeModelClient([]), [])
    assert not result.passed and not third.ran
    assert result.report == "[a] a report\n\n[b] b report"
    assert result.usage.input_tokens == 2


async def test_all_checks_passes_when_every_check_does() -> None:
    result = await AllChecks([Fixed("a", True)]).check(FakeModelClient([]), [])
    assert result.passed


def test_all_checks_needs_a_check() -> None:
    with pytest.raises(ValueError):
        AllChecks([])


def test_feedback_names_the_check_and_clips_the_report() -> None:
    text = feedback("tests", "x" * 10_000)
    assert text.startswith('Self-check "tests" failed')
    assert len(text) < FEEDBACK_REPORT_CHARS + 400
