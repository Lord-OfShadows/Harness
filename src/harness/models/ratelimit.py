"""Client-side request budgeting for tight free-tier limits, plus usage tracking.

Proactive (don't send a request we know will be rejected) beats reactive (send, get a
429, back off). Retries in ``retry.py`` remain the safety net for when the estimate is
wrong or another process shares the quota.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from harness.models.base import ModelClient
from harness.models.retry import RetryPolicy
from harness.types import Message, ModelResponse, ToolSpec, Usage

ClockFn = Callable[[], float]
SleepFn = Callable[[float], Awaitable[None]]


class RateLimiter:
    """Enforces requests/minute, tokens/minute and requests/day budgets.

    Use sliding 60-second windows for RPM and TPM (keep timestamps of recent requests
    and their token counts; drop entries older than 60s). RPD is a simple counter for
    this process.
    """

    def __init__(
        self,
        rpm: int,
        tpm: int,
        rpd: int,
        *,
        clock: ClockFn = time.monotonic,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        """Store limits and set up empty windows.

        Args:
            rpm: Max requests in any 60s window.
            tpm: Max tokens (input + output) in any 60s window.
            rpd: Max requests for this process's lifetime/day.
            clock: Monotonic seconds; injected so tests control time.
            sleep: Injected so tests don't actually wait (pair with a fake clock).

        Raises:
            ValueError: if any limit is ``< 1``.
        """
        raise NotImplementedError("TODO(Arjun): store limits, windows and an asyncio.Lock")

    async def acquire(self, estimated_tokens: int) -> None:
        """Wait until sending a request of ``estimated_tokens`` fits all budgets, then
        reserve it.

        Behaviour:
            - RPD exhausted: raise ``QuotaExhaustedError`` immediately. Never sleep
              until tomorrow.
            - RPM or TPM full: sleep until the oldest entry leaves the window, then
              re-check (loop: other callers may have taken the slot).
            - Concurrent callers: guard checks + reservation with an ``asyncio.Lock`` so
              two coroutines can't both take the last slot.

        Edge cases:
            - ``estimated_tokens > tpm``: it can never fit. Raise ``ValueError``, or let
              it through alone in an empty window? Decide and document.
            - ``estimated_tokens < 0``: ``ValueError``.

        Raises:
            QuotaExhaustedError: daily budget used up.
            ValueError: as above.
        """
        raise NotImplementedError("TODO(Arjun): wait for budget and reserve it")

    def record(self, usage: Usage) -> None:
        """Replace the most recent reservation's *estimated* tokens with the actual
        ``usage``, and add it to the running session totals.

        Edge cases:
            - Usage unknown/zero (provider didn't report): keep the estimate in the
              window, so you under-count rather than ignore.
            - Called with no outstanding reservation: decide whether that's a bug
              (raise ``RuntimeError``) or just accounting.
        """
        raise NotImplementedError("TODO(Arjun): reconcile estimate with actual usage")

    def remaining_today(self) -> int:
        """Requests left in the daily budget (never negative)."""
        raise NotImplementedError("TODO(Arjun): return remaining daily requests")

    @property
    def total_usage(self) -> Usage:
        """Sum of all recorded ``Usage`` this session (for ``harness chat`` to print)."""
        raise NotImplementedError("TODO(Arjun): return accumulated usage")


class RateLimitedClient(ModelClient):
    """Decorator: wraps any ``ModelClient`` with rate limiting and retries.

    Adapters stay simple (one request, map errors); this class adds the policies once.
    """

    def __init__(
        self,
        inner: ModelClient,
        limiter: RateLimiter,
        policy: RetryPolicy,
    ) -> None:
        """Store the wrapped client, limiter and retry policy."""
        raise NotImplementedError("TODO(Arjun): store inner client, limiter and policy")

    @property
    def name(self) -> str:
        """Delegate to the inner client's name."""
        raise NotImplementedError("TODO(Arjun): delegate name")

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        """``acquire`` budget, call ``inner.generate`` under ``retry_async``, ``record``
        usage, return the response.

        Design questions:
            - Acquire once outside the retry loop, or once *per attempt*? Each retry is
              a real request that counts against RPM/RPD.
            - How do you estimate tokens before the call? (A rough chars/4 heuristic over
              the messages is fine for Milestone 1.)

        Raises:
            Whatever ``retry_async`` or ``acquire`` raise.
        """
        raise NotImplementedError("TODO(Arjun): limit, retry, record")
