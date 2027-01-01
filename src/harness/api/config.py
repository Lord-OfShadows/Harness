"""API settings, read from the environment (D-81)."""

from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict, Field

from harness.errors import ConfigError

DEFAULT_REPO_HOSTS = ("github.com", "gitlab.com", "codeberg.org")


class ApiConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    tokens: frozenset[str] = Field(min_length=1)
    repo_hosts: tuple[str, ...] = DEFAULT_REPO_HOSTS
    allow_tests: bool = False
    """Let the agent run the repo's tests: that runs untrusted code on the server."""
    max_active_runs: int = Field(default=2, ge=1)
    runs_per_hour: int = Field(default=10, ge=1)
    """Per token."""
    run_timeout: float = Field(default=900.0, gt=0)
    max_steps: int = Field(default=20, ge=1)
    max_runs_kept: int = Field(default=100, ge=1)
    """Finished runs kept in memory for status and replay; the oldest go first."""


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}") from None


def load_api_config() -> ApiConfig:
    """Read ``HARNESS_API_*`` variables.

    Raises:
        ConfigError: if ``HARNESS_API_TOKENS`` is unset (the API never runs open) or a
            value is invalid.
    """
    tokens = frozenset(t.strip() for t in os.environ.get("HARNESS_API_TOKENS", "").split(","))
    tokens -= {""}
    if not tokens:
        raise ConfigError("HARNESS_API_TOKENS must list at least one token (comma-separated)")
    if any(len(t) < 16 for t in tokens):
        raise ConfigError("API tokens must be at least 16 characters long")
    hosts = os.environ.get("HARNESS_API_REPO_HOSTS", "").strip()
    try:
        return ApiConfig(
            tokens=tokens,
            repo_hosts=tuple(h.strip().lower() for h in hosts.split(",") if h.strip())
            or DEFAULT_REPO_HOSTS,
            allow_tests=os.environ.get("HARNESS_API_RUN_TESTS", "").strip().lower()
            in {"1", "true", "yes"},
            max_active_runs=_int("HARNESS_API_MAX_ACTIVE_RUNS", 2),
            runs_per_hour=_int("HARNESS_API_RUNS_PER_HOUR", 10),
            run_timeout=float(_int("HARNESS_API_RUN_TIMEOUT", 900)),
            max_steps=_int("HARNESS_API_MAX_STEPS", 20),
        )
    except ValueError as exc:
        raise ConfigError(f"invalid API settings: {exc}") from None
