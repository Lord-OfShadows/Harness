"""Tests for harness.safe_env."""

from __future__ import annotations

from harness.safe_env import inherited_env

BASE = {
    "PATH": "/bin",
    "HOME": "/home/a",
    "GH_PAT": "secret",
    "AWS_SESSION": "secret",
    "SHELL": "() { evil; }",
    "Path": "C:\\bin",
    "SystemRoot": "C:\\Windows",
}


def test_posix_keeps_only_allowlisted_names_exactly() -> None:
    assert inherited_env(BASE, windows=False) == {"PATH": "/bin", "HOME": "/home/a"}


def test_windows_matches_names_case_insensitively() -> None:
    env = inherited_env(BASE, windows=True)
    assert env == {"PATH": "/bin", "Path": "C:\\bin", "SystemRoot": "C:\\Windows"}


def test_default_uses_this_platform() -> None:
    assert "GH_PAT" not in inherited_env(BASE)
