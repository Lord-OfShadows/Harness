"""Tests for harness.config.load_settings. conftest strips Harness env vars per test."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.config import DEFAULT_CONTEXT_TOKENS, DEFAULT_GEMINI_RPD, load_settings
from harness.errors import ConfigError


@pytest.fixture
def no_env_file(tmp_path: Path) -> Path:
    """A path to a .env file that does not exist, so a real .env is never read."""
    return tmp_path / ".env"


def test_gemini_needs_key_and_model(no_env_file: Path) -> None:
    with pytest.raises(ConfigError, match="GEMINI_API_KEY, GEMINI_MODEL"):
        load_settings(no_env_file, provider="gemini")


def test_gemini_rate_limits_default_and_override(
    monkeypatch: pytest.MonkeyPatch, no_env_file: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_MODEL", "m")
    assert load_settings(no_env_file).gemini_rpd == DEFAULT_GEMINI_RPD
    monkeypatch.setenv("GEMINI_RPD", "1000")
    assert load_settings(no_env_file).gemini_rpd == 1000


@pytest.mark.parametrize("value", ["ten", "0", "-5"])
def test_bad_rate_limit_is_config_error(
    monkeypatch: pytest.MonkeyPatch, no_env_file: Path, value: str
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_MODEL", "m")
    monkeypatch.setenv("GEMINI_RPM", value)
    with pytest.raises(ConfigError, match="GEMINI_RPM"):
        load_settings(no_env_file)


def test_unknown_provider_is_config_error(no_env_file: Path) -> None:
    with pytest.raises(ConfigError, match="Unknown MODEL_PROVIDER"):
        load_settings(no_env_file, provider="openai")


def test_ollama_needs_model(no_env_file: Path) -> None:
    with pytest.raises(ConfigError, match="OLLAMA_MODEL"):
        load_settings(no_env_file, provider="ollama")


def test_context_tokens_default_override_and_minimum(
    monkeypatch: pytest.MonkeyPatch, no_env_file: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_MODEL", "m")
    assert load_settings(no_env_file).context_tokens == DEFAULT_CONTEXT_TOKENS
    monkeypatch.setenv("HARNESS_CONTEXT_TOKENS", "8000")
    assert load_settings(no_env_file).context_tokens == 8000
    monkeypatch.setenv("HARNESS_CONTEXT_TOKENS", "999")
    with pytest.raises(ConfigError, match="at least 1000"):
        load_settings(no_env_file)
