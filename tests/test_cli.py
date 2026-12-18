"""Tests for harness.cli: argument parsing, event rendering, the stdin approver."""

import pytest


def test_run_command_parses_task_and_repo() -> None:
    pytest.skip("TODO")


def test_run_with_missing_repo_exits_with_config_code() -> None:
    pytest.skip("TODO")


def test_render_event_prints_each_event_type() -> None:
    pytest.skip("TODO")


def test_render_event_truncates_long_tool_output() -> None:
    pytest.skip("TODO")


def test_render_event_unknown_event_fails_loudly() -> None:
    pytest.skip("TODO")


async def test_stdin_approver_yes_approves() -> None:
    pytest.skip("TODO")


async def test_stdin_approver_empty_line_refuses() -> None:
    pytest.skip("TODO")


async def test_stdin_approver_eof_refuses() -> None:
    pytest.skip("TODO")


def test_build_policy_allows_read_tools_and_asks_for_others() -> None:
    pytest.skip("TODO")


def test_build_registry_registers_read_file_and_list_dir() -> None:
    pytest.skip("TODO")
