"""Tests for harness.models.retry."""

from __future__ import annotations

import asyncio

import pytest

from harness.errors import (
    AuthenticationError,
    InvalidRequestError,
    ModelTimeoutError,
    QuotaExhaustedError,
    RateLimitedError,
    ServerError,
)
from harness.models.retry import RetryPolicy, compute_backoff, is_retryable, retry_async
from tests.conftest import FakeClock

POLICY = RetryPolicy(max_attempts=4, base_delay=1.0, max_delay=30.0)


class Script:
    """Raises the scripted errors in order, then returns ``result``."""

    def __init__(self, *errors: Exception, result: str = "ok") -> None:
        self.errors = list(errors)
        self.result = result
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.result


# --- compute_backoff ---------------------------------------------------------------


def test_backoff_doubles_cap_each_attempt_with_rng_at_max() -> None:
    delays = [compute_backoff(n, POLICY, rng=lambda: 1.0) for n in (1, 2, 3, 4)]
    assert delays == [1.0, 2.0, 4.0, 8.0]


def test_backoff_is_zero_when_rng_returns_zero() -> None:
    assert compute_backoff(3, POLICY, rng=lambda: 0.0) == 0.0


def test_backoff_never_exceeds_max_delay() -> None:
    assert compute_backoff(20, POLICY, rng=lambda: 1.0) == POLICY.max_delay


def test_backoff_huge_attempt_does_not_overflow() -> None:
    assert compute_backoff(10_000, POLICY, rng=lambda: 0.5) == POLICY.max_delay / 2


def test_backoff_rejects_attempt_below_one() -> None:
    with pytest.raises(ValueError):
        compute_backoff(0, POLICY)


# --- is_retryable ------------------------------------------------------------------


def test_rate_limited_server_and_timeout_errors_are_retryable() -> None:
    assert is_retryable(RateLimitedError("x"))
    assert is_retryable(ServerError("x"))
    assert is_retryable(ModelTimeoutError("x"))


def test_auth_invalid_request_and_quota_errors_are_not_retryable() -> None:
    assert not is_retryable(AuthenticationError("x"))
    assert not is_retryable(InvalidRequestError("x"))
    assert not is_retryable(QuotaExhaustedError("x"))


def test_non_harness_exceptions_are_not_retryable() -> None:
    assert not is_retryable(ValueError("x"))
    assert not is_retryable(asyncio.CancelledError())


# --- retry_async -------------------------------------------------------------------


async def test_returns_immediately_on_first_success_without_sleeping(
    fake_clock: FakeClock,
) -> None:
    fn = Script()
    assert await retry_async(fn, POLICY, sleep=fake_clock.sleep) == "ok"
    assert fn.calls == 1
    assert fake_clock.sleeps == []


async def test_retries_on_429_then_succeeds(fake_clock: FakeClock) -> None:
    fn = Script(RateLimitedError("429"), RateLimitedError("429"))
    result = await retry_async(fn, POLICY, sleep=fake_clock.sleep, rng=lambda: 1.0)
    assert result == "ok"
    assert fn.calls == 3
    assert fake_clock.sleeps == [1.0, 2.0]


async def test_retries_on_503_then_succeeds(fake_clock: FakeClock) -> None:
    fn = Script(ServerError("503"))
    assert await retry_async(fn, POLICY, sleep=fake_clock.sleep) == "ok"
    assert fn.calls == 2


async def test_does_not_retry_400(fake_clock: FakeClock) -> None:
    fn = Script(InvalidRequestError("400"))
    with pytest.raises(InvalidRequestError):
        await retry_async(fn, POLICY, sleep=fake_clock.sleep)
    assert fn.calls == 1
    assert fake_clock.sleeps == []


async def test_does_not_retry_quota_exhausted(fake_clock: FakeClock) -> None:
    fn = Script(QuotaExhaustedError("daily"))
    with pytest.raises(QuotaExhaustedError):
        await retry_async(fn, POLICY, sleep=fake_clock.sleep)
    assert fn.calls == 1


async def test_gives_up_after_max_attempts_and_reraises_last_error(
    fake_clock: FakeClock,
) -> None:
    errors = [ServerError(f"fail {n}") for n in range(POLICY.max_attempts)]
    fn = Script(*errors)
    with pytest.raises(ServerError) as info:
        await retry_async(fn, POLICY, sleep=fake_clock.sleep)
    assert info.value is errors[-1]
    assert fn.calls == POLICY.max_attempts
    assert len(fake_clock.sleeps) == POLICY.max_attempts - 1


async def test_honours_retry_after_instead_of_computed_backoff(fake_clock: FakeClock) -> None:
    fn = Script(RateLimitedError("429", retry_after=45.0))
    await retry_async(fn, POLICY, sleep=fake_clock.sleep, rng=lambda: 1.0)
    assert fake_clock.sleeps == [45.0]


async def test_retry_after_longer_than_max_retry_after_is_reraised(
    fake_clock: FakeClock,
) -> None:
    fn = Script(RateLimitedError("429", retry_after=POLICY.max_retry_after + 1))
    with pytest.raises(RateLimitedError):
        await retry_async(fn, POLICY, sleep=fake_clock.sleep)
    assert fn.calls == 1
    assert fake_clock.sleeps == []


async def test_calls_fn_afresh_each_attempt(fake_clock: FakeClock) -> None:
    created: list[int] = []

    async def make() -> str:
        created.append(1)
        if len(created) < 3:
            raise ModelTimeoutError("timeout")
        return "done"

    assert await retry_async(make, POLICY, sleep=fake_clock.sleep) == "done"
    assert len(created) == 3


async def test_rejects_policy_with_zero_attempts() -> None:
    with pytest.raises(ValueError):
        await retry_async(Script(), RetryPolicy(max_attempts=0))
