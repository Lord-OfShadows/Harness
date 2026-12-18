"""Shared pytest fixtures.

Rule: fixtures here must never construct stubbed classes (e.g. ``FakeModelClient``)
until they are implemented. A fixture that raises ``NotImplementedError`` turns a
skipped test into an error, because fixtures run before the test body's
``pytest.skip``.
"""

from __future__ import annotations

import pytest

_HARNESS_ENV_VARS = (
    "MODEL_PROVIDER",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_RPM",
    "GEMINI_TPM",
    "GEMINI_RPD",
    "OLLAMA_HOST",
    "OLLAMA_MODEL",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip Harness env vars for every test so nothing can reach a real API by accident."""
    for name in _HARNESS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


class FakeClock:
    """Controllable time for RateLimiter/retry tests.

    Pass ``clock.now`` as ``clock=`` and ``clock.sleep`` as ``sleep=``: sleeping advances
    time instantly, and every requested delay is recorded in ``sleeps``.
    """

    def __init__(self, start: float = 0.0) -> None:
        self._now = start
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self._now += seconds


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()
