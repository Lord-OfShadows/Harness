"""Tests for harness.tools.builtin.read_file.ReadFileTool (use tmp_path as the repo root)."""

import pytest


async def test_reads_file_relative_to_root() -> None:
    pytest.skip("TODO")


async def test_reads_file_in_subdirectory() -> None:
    pytest.skip("TODO")


async def test_parent_traversal_outside_root_raises_tool_error() -> None:
    pytest.skip("TODO")


async def test_absolute_path_outside_root_raises_tool_error() -> None:
    pytest.skip("TODO")


async def test_symlink_pointing_outside_root_raises_tool_error() -> None:
    pytest.skip("TODO")


async def test_missing_file_raises_tool_error() -> None:
    pytest.skip("TODO")


async def test_directory_path_raises_tool_error_suggesting_list_dir() -> None:
    pytest.skip("TODO")


async def test_non_utf8_file_follows_chosen_policy() -> None:
    pytest.skip("TODO")


async def test_large_file_follows_chosen_size_policy() -> None:
    pytest.skip("TODO")
