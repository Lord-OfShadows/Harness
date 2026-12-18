"""Settings loaded from the environment and an optional ``.env`` file.

Precedence (highest first): real environment variables, then ``.env``, then defaults.
``load_dotenv`` never overrides variables that are already set, which gives that order.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, get_args

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, ConfigDict

from harness.errors import ConfigError

Provider = Literal["gemini", "ollama"]

DEFAULT_OLLAMA_HOST = "http://localhost:11434"

# Conservative free-tier defaults. Limits differ per model and change often: check
# Google AI Studio and override with GEMINI_RPM / GEMINI_TPM / GEMINI_RPD.
DEFAULT_GEMINI_RPM = 10
DEFAULT_GEMINI_TPM = 250_000
DEFAULT_GEMINI_RPD = 250


class Settings(BaseModel):
    """Validated runtime configuration. Immutable once loaded."""

    model_config = ConfigDict(frozen=True)

    provider: Provider
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    gemini_rpm: int = DEFAULT_GEMINI_RPM
    gemini_tpm: int = DEFAULT_GEMINI_TPM
    gemini_rpd: int = DEFAULT_GEMINI_RPD
    ollama_host: str = DEFAULT_OLLAMA_HOST
    ollama_model: str | None = None


def _get(name: str) -> str | None:
    """Return an env var, treating unset and empty/whitespace-only values as ``None``."""
    value = os.environ.get(name, "").strip()
    return value or None


def _get_positive_int(name: str, default: int) -> int:
    """An env var as an integer >= 1, or ``default`` if unset."""
    raw = _get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}") from None
    if value < 1:
        raise ConfigError(f"{name} must be at least 1, got {value}")
    return value


def load_settings(env_file: Path | None = None, *, provider: str | None = None) -> Settings:
    """Load and validate settings.

    Args:
        env_file: Path to a ``.env`` file. If ``None``, ``python-dotenv`` searches for
            ``.env`` starting from the current directory. A missing file is not an error.
        provider: Overrides ``MODEL_PROVIDER`` (used by ``harness chat --provider``).

    Returns:
        A frozen ``Settings``.

    Raises:
        ConfigError: if the provider is unknown, or the selected provider is missing
            what it needs (Gemini: API key and model; Ollama: model).
    """
    load_dotenv(dotenv_path=env_file or find_dotenv(usecwd=True), override=False)

    chosen = (provider or _get("MODEL_PROVIDER") or "gemini").lower()
    if chosen not in get_args(Provider):
        valid = ", ".join(get_args(Provider))
        raise ConfigError(f"Unknown MODEL_PROVIDER {chosen!r}; expected one of: {valid}")

    settings = Settings(
        provider=chosen,  # validated against Provider above; pydantic re-checks it
        gemini_api_key=_get("GEMINI_API_KEY"),
        gemini_model=_get("GEMINI_MODEL"),
        gemini_rpm=_get_positive_int("GEMINI_RPM", DEFAULT_GEMINI_RPM),
        gemini_tpm=_get_positive_int("GEMINI_TPM", DEFAULT_GEMINI_TPM),
        gemini_rpd=_get_positive_int("GEMINI_RPD", DEFAULT_GEMINI_RPD),
        ollama_host=_get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST,
        ollama_model=_get("OLLAMA_MODEL"),
    )

    missing: list[str] = []
    if settings.provider == "gemini":
        if settings.gemini_api_key is None:
            missing.append("GEMINI_API_KEY")
        if settings.gemini_model is None:
            missing.append("GEMINI_MODEL")
    elif settings.ollama_model is None:
        missing.append("OLLAMA_MODEL")
    if missing:
        raise ConfigError(
            f"provider={settings.provider} needs {', '.join(missing)} "
            "(set them in .env; see .env.example)"
        )

    return settings
