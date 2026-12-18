"""Tests for harness.tools.registry (ToolRegistry and Tool.spec)."""

import pytest


def test_register_then_get_returns_the_tool() -> None:
    pytest.skip("TODO")


def test_get_unknown_name_returns_none() -> None:
    pytest.skip("TODO")


def test_register_duplicate_name_raises_value_error() -> None:
    pytest.skip("TODO")


def test_specs_returned_in_registration_order() -> None:
    pytest.skip("TODO")


def test_tool_spec_built_from_args_model_schema() -> None:
    pytest.skip("TODO")


async def test_execute_runs_tool_and_returns_success_result() -> None:
    pytest.skip("TODO")


async def test_execute_unknown_tool_returns_error_result_listing_available_tools() -> None:
    pytest.skip("TODO")


async def test_execute_invalid_arguments_returns_error_result_with_validation_message() -> None:
    pytest.skip("TODO")


async def test_execute_tool_error_returns_error_result_with_its_message() -> None:
    pytest.skip("TODO")


async def test_execute_unexpected_exception_returns_short_internal_error_result() -> None:
    pytest.skip("TODO")


async def test_execute_unexpected_exception_logs_traceback() -> None:
    pytest.skip("TODO")


async def test_execute_lets_cancelled_error_propagate() -> None:
    pytest.skip("TODO")


async def test_execute_result_references_the_call() -> None:
    pytest.skip("TODO")
