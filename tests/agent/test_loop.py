"""Tests for harness.agent.loop.

The constructor tests are complete. The ``run_loop`` tests are Arjun's: drive the loop
with ``FakeModelClient`` (scripted replies), a registry with small test tools, a policy
and ``AutoApprover``, then collect ``[e async for e in core.run_loop("task")]`` and
check the events and ``client.calls``.
"""

from typing import cast

import pytest

from harness.agent.loop import DEFAULT_MAX_ERRORS_IN_A_ROW, DEFAULT_MAX_STEPS, AgentCore
from harness.models.fake import FakeModelClient
from harness.tools.permissions import AutoApprover, PermissionPolicy
from harness.tools.registry import ToolRegistry

# ToolRegistry and PermissionPolicy constructors are still stubs, so the constructor
# tests use placeholders. Replace them with real instances once those exist.
REGISTRY = cast(ToolRegistry, object())
POLICY = cast(PermissionPolicy, object())


def make_core(**limits: int) -> AgentCore:
    return AgentCore(
        client=FakeModelClient([]),
        registry=REGISTRY,
        policy=POLICY,
        approver=AutoApprover(False),
        **limits,
    )


def test_defaults_match_architecture_doc() -> None:
    core = make_core()
    assert core.max_steps == DEFAULT_MAX_STEPS == 20
    assert core.max_errors_in_a_row == DEFAULT_MAX_ERRORS_IN_A_ROW == 3


@pytest.mark.parametrize("limit", ["max_steps", "max_errors_in_a_row"])
@pytest.mark.parametrize("value", [0, -1])
def test_rejects_limits_below_one(limit: str, value: int) -> None:
    with pytest.raises(ValueError, match=limit):
        make_core(**{limit: value})


# --- run_loop: TODO(Arjun) ---


def test_final_answer_yields_step_started_model_text_then_done() -> None:
    pytest.skip("TODO")


def test_tool_call_runs_and_result_is_sent_back_to_model() -> None:
    pytest.skip("TODO")


def test_every_tool_call_requested_gets_one_tool_finished() -> None:
    pytest.skip("TODO")


def test_all_results_from_one_reply_are_in_history_before_next_model_call() -> None:
    pytest.skip("TODO")


def test_denied_call_is_not_run_and_result_contains_reason() -> None:
    pytest.skip("TODO")


def test_ask_yields_permission_required_and_runs_when_approved() -> None:
    pytest.skip("TODO")


def test_ask_refused_by_approver_returns_error_result() -> None:
    pytest.skip("TODO")


def test_stops_with_done_after_max_steps() -> None:
    pytest.skip("TODO")


def test_stops_with_done_after_max_errors_in_a_row() -> None:
    pytest.skip("TODO")


def test_successful_result_resets_error_count() -> None:
    pytest.skip("TODO")


def test_model_error_yields_error_as_last_event() -> None:
    pytest.skip("TODO")


def test_exactly_one_terminal_event_and_it_is_last() -> None:
    pytest.skip("TODO")


def test_core_can_run_two_tasks_with_fresh_history() -> None:
    pytest.skip("TODO")
