"""Client-side request budgeting for tight free-tier limits, plus usage tracking.

Proactive (don't send a request we know will be rejected) beats reactive (send, get a
429, back off). Retries in ``retry.py`` remain the safety net for when the estimate is
wrong or another process shares the quota.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from harness.errors import QuotaExhaustedError
from harness.models.base import ModelClient
from harness.models.retry import RandomFn, RetryPolicy, retry_async
from harness.types import Message, ModelResponse, ToolSpec, Usage

ClockFn = Callable[[], float]
SleepFn = Callable[[float], Awaitable[None]]

WINDOW_SECONDS = 60.0
CHARS_PER_TOKEN = 4


@dataclass
class Reservation:
    """One request's slot in the rate limiter's window (D-18)."""

    sent_at: float
    tokens: int
    recorded: bool = False


class RateLimiter:
    """Enforces requests/minute and tokens/minute (sliding 60 s windows) and
    requests/day (a counter for this process) (D-18)."""

    def __init__(
        self,
        rpm: int,
        tpm: int,
        rpd: int,
        *,
        clock: ClockFn = time.monotonic,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        for label, value in (("rpm", rpm), ("tpm", tpm), ("rpd", rpd)):
            if value < 1:
                raise ValueError(f"{label} must be >= 1, got {value}")
        self._rpm = rpm
        self._tpm = tpm
        self._rpd = rpd
        self._clock = clock
        self._sleep = sleep
        self._window: deque[Reservation] = deque()
        self._sent_today = 0
        self._total = Usage()
        self._lock = asyncio.Lock()

    async def acquire(self, estimated_tokens: int) -> Reservation:
        """Wait until a request of ``estimated_tokens`` fits every budget, then reserve
        it and return the reservation to pass to ``record``.

        A request larger than the whole TPM budget is let through alone, once the window
        is empty: otherwise it could never be sent.

        Raises:
            QuotaExhaustedError: the daily budget is used up (never waits for tomorrow).
            ValueError: ``estimated_tokens`` is negative.
        """
        if estimated_tokens < 0:
            raise ValueError(f"estimated_tokens must be >= 0, got {estimated_tokens}")
        # The lock makes waiting callers queue up in order, and stops two of them from
        # taking the last free slot at the same time.
        async with self._lock:
            while True:
                if self._sent_today >= self._rpd:
                    raise QuotaExhaustedError(
                        f"daily request budget used up ({self._rpd} requests)"
                    )
                now = self._clock()
                self._drop_expired(now)
                if self._fits(estimated_tokens):
                    reservation = Reservation(sent_at=now, tokens=estimated_tokens)
                    self._window.append(reservation)
                    self._sent_today += 1
                    return reservation
                # Wait until the oldest request leaves the window, then check again.
                await self._sleep(self._window[0].sent_at + WINDOW_SECONDS - now)

    def record(self, reservation: Reservation, usage: Usage) -> None:
        """Replace the reservation's estimate with the actual token count, and add
        ``usage`` to the session total. If the count is unknown, keep the estimate.

        Raises:
            RuntimeError: the reservation was already recorded.
        """
        if reservation.recorded:
            raise RuntimeError("reservation already recorded")
        reservation.recorded = True
        if usage.total_tokens is not None:
            reservation.tokens = usage.total_tokens
        self._total = self._total + usage

    def remaining_today(self) -> int:
        """Requests left in the daily budget (never negative)."""
        return max(self._rpd - self._sent_today, 0)

    @property
    def total_usage(self) -> Usage:
        """Sum of all recorded usage this session."""
        return self._total

    def _drop_expired(self, now: float) -> None:
        while self._window and self._window[0].sent_at + WINDOW_SECONDS <= now:
            self._window.popleft()

    def _fits(self, tokens: int) -> bool:
        if len(self._window) >= self._rpm:
            return False
        if not self._window:
            return True
        return sum(r.tokens for r in self._window) + tokens <= self._tpm


def estimate_tokens(messages: list[Message], tools: list[ToolSpec] | None = None) -> int:
    """Rough input-token estimate (about 4 characters per token) for budgeting only."""
    chars = 0
    for message in messages:
        chars += len(message.content or "")
        for call in message.tool_calls:
            chars += len(call.name) + len(json.dumps(dict(call.arguments), default=str))
    for spec in tools or []:
        chars += len(spec.name) + len(spec.description) + len(json.dumps(spec.parameters))
    return math.ceil(chars / CHARS_PER_TOKEN)


class RateLimitedClient(ModelClient):
    """Wraps any ``ModelClient`` with retries (D-3) and, if given, the rate limiter.

    ``limiter=None`` means retries only, e.g. for a local Ollama server with no quota.
    """

    def __init__(
        self,
        inner: ModelClient,
        limiter: RateLimiter | None,
        policy: RetryPolicy,
        *,
        sleep: SleepFn = asyncio.sleep,
        rng: RandomFn = random.random,
    ) -> None:
        self._inner = inner
        self._limiter = limiter
        self._policy = policy
        self._sleep = sleep
        self._rng = rng

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def limiter(self) -> RateLimiter | None:
        """The limiter, so callers can read ``total_usage`` and ``remaining_today``."""
        return self._limiter

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        """Acquire budget, call the inner client, record usage; retry transient errors.

        Budget is acquired once per *attempt*: every retry is a real request that counts
        against the provider's limits (D-18).
        """
        limiter = self._limiter
        estimate = estimate_tokens(messages, tools) if limiter is not None else 0

        async def attempt() -> ModelResponse:
            if limiter is None:
                return await self._inner.generate(messages, tools)
            reservation = await limiter.acquire(estimate)
            response = await self._inner.generate(messages, tools)
            limiter.record(reservation, response.usage)
            return response

        return await retry_async(attempt, self._policy, sleep=self._sleep, rng=self._rng)

    async def aclose(self) -> None:
        await self._inner.aclose()
