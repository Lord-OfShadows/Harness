"""Retry with exponential backoff and jitter for transient model errors (D-3, D-17)."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from harness.errors import RateLimitedError, RetryableModelError

log = logging.getLogger(__name__)

SleepFn = Callable[[float], Awaitable[None]]
RandomFn = Callable[[], float]


@dataclass(frozen=True)
class RetryPolicy:
    """How aggressively to retry.

    Attributes:
        max_attempts: Total attempts including the first (5 = 1 try + 4 retries).
        base_delay: Seconds; the backoff cap for the first retry, before jitter.
        max_delay: Seconds; no computed backoff exceeds this.
        max_retry_after: Seconds; the longest server-requested wait (``Retry-After``)
            we are willing to honour. A longer one is re-raised at once.
    """

    max_attempts: int = 5
    base_delay: float = 1.0
    max_delay: float = 30.0
    max_retry_after: float = 120.0


def compute_backoff(attempt: int, policy: RetryPolicy, rng: RandomFn = random.random) -> float:
    """Full-jitter backoff before retry number ``attempt`` (1-based), in seconds."""
    if attempt < 1:
        raise ValueError(f"attempt must be >= 1, got {attempt}")
    # Cap the exponent before computing so a huge attempt can't overflow to inf.
    exponent = min(attempt - 1, 64)
    cap = min(policy.max_delay, policy.base_delay * 2.0**exponent)
    return rng() * cap


def is_retryable(exc: BaseException) -> bool:
    """True only for transient model errors (D-3)."""
    return isinstance(exc, RetryableModelError)


async def retry_async[T](
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    sleep: SleepFn = asyncio.sleep,
    rng: RandomFn = random.random,
) -> T:
    """Call ``fn`` until it succeeds, a non-retryable error occurs, or attempts run out.

    ``fn`` is called afresh each attempt. After the last attempt the last error is
    re-raised unchanged (D-3).
    """
    if policy.max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {policy.max_attempts}")

    attempt = 1
    while True:
        try:
            return await fn()
        except Exception as exc:
            if not is_retryable(exc) or attempt >= policy.max_attempts:
                raise
            delay = _delay_for(exc, attempt, policy, rng)
            log.warning(
                "attempt %d/%d failed (%s: %s); retrying in %.1fs",
                attempt,
                policy.max_attempts,
                type(exc).__name__,
                exc,
                delay,
            )
            await sleep(delay)
            attempt += 1


def _delay_for(exc: Exception, attempt: int, policy: RetryPolicy, rng: RandomFn) -> float:
    """The server's ``retry_after`` if it gave one we accept, else computed backoff.

    Raises ``exc`` itself if the server asks for a longer wait than
    ``policy.max_retry_after``: waiting less would only earn another 429.
    """
    if isinstance(exc, RateLimitedError) and exc.retry_after is not None:
        if exc.retry_after > policy.max_retry_after:
            raise exc
        return exc.retry_after
    return compute_backoff(attempt, policy, rng)
