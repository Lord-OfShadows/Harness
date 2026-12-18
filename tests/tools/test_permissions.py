"""Tests for harness.tools.permissions."""

import pytest

from harness.tools.permissions import AutoApprover
from harness.types import ToolCall

CALL = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})


def test_decide_returns_rule_verdict_for_known_tool() -> None:
    pytest.skip("TODO")


def test_decide_returns_default_verdict_for_tool_without_rule() -> None:
    pytest.skip("TODO")


def test_decide_reason_says_whether_rule_or_default_applied() -> None:
    pytest.skip("TODO")


def test_decision_is_frozen() -> None:
    pytest.skip("TODO")


def test_default_is_ask_when_not_given() -> None:
    pytest.skip("TODO")


def test_rules_mapping_copied_so_later_changes_do_not_affect_policy() -> None:
    pytest.skip("TODO")


async def test_auto_approver_true_approves_every_call() -> None:
    assert await AutoApprover(True).approve(CALL) is True


async def test_auto_approver_false_refuses_every_call() -> None:
    assert await AutoApprover(False).approve(CALL) is False
