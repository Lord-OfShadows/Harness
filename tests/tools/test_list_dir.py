"""Tests for harness.tools.builtin.list_dir.ListDirTool (use tmp_path as the repo root)."""

import pytest


async def test_lists_root_by_default() -> None:
    pytest.skip("TODO")


async def test_entries_sorted_and_directories_marked() -> None:
    pytest.skip("TODO")


async def test_lists_subdirectory() -> None:
    pytest.skip("TODO")


async def test_parent_traversal_outside_root_raises_tool_error() -> None:
    pytest.skip("TODO")


async def test_missing_directory_raises_tool_error() -> None:
    pytest.skip("TODO")


async def test_file_path_raises_tool_error_suggesting_read_file() -> None:
    pytest.skip("TODO")


async def test_empty_directory_follows_chosen_policy() -> None:
    pytest.skip("TODO")


async def test_noise_directories_hidden_if_chosen() -> None:
    pytest.skip("TODO")
