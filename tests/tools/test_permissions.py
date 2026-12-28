"""Tests for harness.tools.permissions."""

import pytest
from pydantic import ValidationError

from harness.tools.permissions import AutoApprover, PermissionPolicy, Verdict
from harness.types import ToolCall

CALL = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})


POLICY = PermissionPolicy({"read_file": Verdict.ALLOW, "edit_file": Verdict.DENY})


def test_decide_returns_rule_verdict_for_known_tool() -> None:
    assert POLICY.decide(CALL).verdict is Verdict.ALLOW
    assert POLICY.decide(CALL.model_copy(update={"name": "edit_file"})).verdict is Verdict.DENY


def test_decide_returns_default_verdict_for_tool_without_rule() -> None:
    policy = PermissionPolicy({}, default=Verdict.DENY)
    assert policy.decide(CALL).verdict is Verdict.DENY


def test_decide_reason_says_whether_rule_or_default_applied() -> None:
    assert POLICY.decide(CALL).reason == "rule for read_file: allow"
    other = CALL.model_copy(update={"name": "run_tests"})
    assert POLICY.decide(other).reason == "no rule for run_tests; default is ask"


def test_decision_is_frozen() -> None:
    decision = POLICY.decide(CALL)
    with pytest.raises(ValidationError):
        decision.verdict = Verdict.DENY  # type: ignore[misc]


def test_default_is_ask_when_not_given() -> None:
    assert PermissionPolicy({}).decide(CALL).verdict is Verdict.ASK


def test_rules_mapping_copied_so_later_changes_do_not_affect_policy() -> None:
    rules = {"read_file": Verdict.ALLOW}
    policy = PermissionPolicy(rules)
    rules["read_file"] = Verdict.DENY
    assert policy.decide(CALL).verdict is Verdict.ALLOW


async def test_auto_approver_true_approves_every_call() -> None:
    assert await AutoApprover(True).approve(CALL) is True


async def test_auto_approver_false_refuses_every_call() -> None:
    assert await AutoApprover(False).approve(CALL) is False
