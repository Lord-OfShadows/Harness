"""Retry with exponential backoff and jitter for transient model errors."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

SleepFn = Callable[[float], Awaitable[None]]
RandomFn = Callable[[], float]


@dataclass(frozen=True)
class RetryPolicy:
    """How aggressively to retry.

    Attributes:
        max_attempts: Total attempts including the first (so 5 = 1 try + 4 retries).
        base_delay: Seconds; the backoff cap for attempt 1 before jitter.
        max_delay: Seconds; no single wait exceeds this (also caps ``retry_after``?
            Decide: if the server says "wait 60s" and max_delay is 30, which wins?).
    """

    max_attempts: int = 5
    base_delay: float = 1.0
    max_delay: float = 30.0


def compute_backoff(attempt: int, policy: RetryPolicy, rng: RandomFn = random.random) -> float:
    """Return how long to sleep before retry number ``attempt``.

    Use "full jitter": ``rng() * min(policy.max_delay, policy.base_delay * 2 ** (attempt - 1))``.
    Jitter spreads out clients that failed at the same moment so they don't all retry
    in lockstep (the thundering herd).

    Args:
        attempt: 1 for the first retry, 2 for the second, ...
        policy: Delay parameters.
        rng: Returns a float in ``[0, 1)``; injected so tests are deterministic.

    Returns:
        A delay in ``[0, policy.max_delay]``.

    Edge cases:
        - Large ``attempt`` must not overflow (``2 ** 1000`` as float is inf → cap first).

    Raises:
        ValueError: if ``attempt < 1``.
    """
    raise NotImplementedError("TODO(Arjun): exponential backoff with full jitter")


def is_retryable(exc: BaseException) -> bool:
    """Return ``True`` only for errors that may succeed if retried.

    Decide purely by type: ``RetryableModelError`` subclasses are retryable; everything
    else (``AuthenticationError``, ``InvalidRequestError``, ``QuotaExhaustedError``,
    non-Harness exceptions, ``asyncio.CancelledError``) is not.
    """
    raise NotImplementedError("TODO(Arjun): classify retryable errors")


async def retry_async[T](
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    sleep: SleepFn = asyncio.sleep,
    rng: RandomFn = random.random,
) -> T:
    """Call ``fn`` until it succeeds, a non-retryable error occurs, or attempts run out.

    Args:
        fn: Zero-argument coroutine factory. Called afresh each attempt (a coroutine
            object can only be awaited once, so you can't pass one in directly).
        policy: Attempts and delays.
        sleep: Injected so tests run instantly and can record the delays.
        rng: Injected for deterministic jitter in tests.

    Returns:
        Whatever ``fn`` returns on the first successful attempt.

    Behaviour:
        - Non-retryable error: re-raise immediately, unchanged.
        - ``RateLimitedError`` with ``retry_after``: wait that long instead of the
          computed backoff (subject to your ``max_delay`` decision).
        - After ``max_attempts`` failures, re-raise the *last* error. It is a
          ``RetryableModelError``, which is a ``ModelError``, so callers that catch
          ``ModelError`` (D-3) see it. Decide whether to wrap it in a plain
          ``ModelError`` instead, so no outer layer retries it a second time.
        - Log each retry at WARNING with attempt number, delay and error.

    Raises:
        ValueError: if ``policy.max_attempts < 1``.
        The last error from ``fn``, as described above.
    """
    raise NotImplementedError("TODO(Arjun): retry loop")
