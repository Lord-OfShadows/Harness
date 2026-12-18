"""Tests for harness.models.ratelimit. Drive time with the ``fake_clock`` fixture."""

from __future__ import annotations

import asyncio

import pytest

from harness.errors import QuotaExhaustedError, RateLimitedError
from harness.models.fake import FakeModelClient
from harness.models.ratelimit import RateLimitedClient, RateLimiter, estimate_tokens
from harness.models.retry import RetryPolicy
from harness.types import Message, ModelResponse, StopReason, ToolSpec, Usage
from tests.conftest import FakeClock


def _limiter(clock: FakeClock, rpm: int = 10, tpm: int = 1000, rpd: int = 100) -> RateLimiter:
    return RateLimiter(rpm, tpm, rpd, clock=clock.now, sleep=clock.sleep)


def _reply(usage: Usage | None = None) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content="ok"),
        stop_reason=StopReason.END_TURN,
        usage=usage or Usage(),
    )


# --- RateLimiter -----------------------------------------------------------------


@pytest.mark.parametrize(("rpm", "tpm", "rpd"), [(0, 1, 1), (1, 0, 1), (1, 1, 0), (-1, 1, 1)])
def test_rejects_non_positive_limits(rpm: int, tpm: int, rpd: int) -> None:
    with pytest.raises(ValueError):
        RateLimiter(rpm, tpm, rpd)


async def test_acquire_does_not_wait_when_under_all_limits(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock)
    for _ in range(5):
        await limiter.acquire(10)
    assert fake_clock.sleeps == []


async def test_acquire_blocks_when_rpm_exhausted_until_window_slides(
    fake_clock: FakeClock,
) -> None:
    limiter = _limiter(fake_clock, rpm=2)
    await limiter.acquire(1)
    fake_clock.advance(10)
    await limiter.acquire(1)
    await limiter.acquire(1)
    # The first request (t=0) leaves the window at t=60; we were at t=10.
    assert fake_clock.sleeps == [50.0]
    assert fake_clock.now() == 60.0


async def test_acquire_blocks_when_tpm_would_be_exceeded(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock, tpm=100)
    await limiter.acquire(80)
    await limiter.acquire(30)
    assert fake_clock.sleeps == [60.0]


async def test_old_requests_leave_the_window_after_60_seconds(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock, rpm=1)
    await limiter.acquire(1)
    fake_clock.advance(60)
    await limiter.acquire(1)
    assert fake_clock.sleeps == []


async def test_raises_quota_exhausted_when_daily_limit_hit(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock, rpd=2)
    await limiter.acquire(1)
    await limiter.acquire(1)
    with pytest.raises(QuotaExhaustedError):
        await limiter.acquire(1)
    assert fake_clock.sleeps == []


async def test_request_larger_than_tpm_is_let_through_alone(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock, tpm=100)
    await limiter.acquire(10)
    await limiter.acquire(500)
    # It waited for the window to empty, then went through on its own.
    assert fake_clock.sleeps == [60.0]


async def test_rejects_negative_token_estimate(fake_clock: FakeClock) -> None:
    with pytest.raises(ValueError):
        await _limiter(fake_clock).acquire(-1)


async def test_concurrent_acquires_never_exceed_rpm(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock, rpm=3)
    times: list[float] = []

    async def take() -> None:
        await limiter.acquire(1)
        times.append(fake_clock.now())

    await asyncio.gather(*(take() for _ in range(7)))
    for start in times:
        in_window = [t for t in times if start <= t < start + 60]
        assert len(in_window) <= 3
    assert sorted(times) == [0, 0, 0, 60, 60, 60, 120]


async def test_record_replaces_estimate_with_actual_tokens(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock, tpm=100)
    reservation = await limiter.acquire(90)
    limiter.record(reservation, Usage(input_tokens=5, output_tokens=5))
    assert reservation.tokens == 10
    await limiter.acquire(85)  # fits now that the first request counts as 10
    assert fake_clock.sleeps == []


async def test_record_keeps_estimate_when_usage_unknown(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock)
    reservation = await limiter.acquire(42)
    limiter.record(reservation, Usage())
    assert reservation.tokens == 42


async def test_record_twice_raises(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock)
    reservation = await limiter.acquire(1)
    limiter.record(reservation, Usage())
    with pytest.raises(RuntimeError):
        limiter.record(reservation, Usage())


async def test_total_usage_sums_all_recorded_calls(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock)
    limiter.record(await limiter.acquire(1), Usage(input_tokens=3, output_tokens=4))
    limiter.record(await limiter.acquire(1), Usage(input_tokens=10, thinking_tokens=2))
    assert limiter.total_usage == Usage(input_tokens=13, output_tokens=4, thinking_tokens=2)


async def test_remaining_today_counts_down_and_never_goes_negative(
    fake_clock: FakeClock,
) -> None:
    limiter = _limiter(fake_clock, rpd=2)
    assert limiter.remaining_today() == 2
    await limiter.acquire(1)
    assert limiter.remaining_today() == 1
    await limiter.acquire(1)
    assert limiter.remaining_today() == 0
    with pytest.raises(QuotaExhaustedError):
        await limiter.acquire(1)
    assert limiter.remaining_today() == 0


def test_estimate_tokens_counts_text_tool_calls_and_specs() -> None:
    assert estimate_tokens([Message(role="user", content="a" * 40)]) == 10
    spec = ToolSpec(name="t", description="d")
    assert estimate_tokens([Message(role="user", content="a" * 40)], [spec]) > 10


# --- RateLimitedClient -----------------------------------------------------------

USER = [Message(role="user", content="hi")]
POLICY = RetryPolicy(max_attempts=3)


async def test_wrapped_client_returns_inner_response(fake_clock: FakeClock) -> None:
    reply = _reply()
    client = RateLimitedClient(FakeModelClient([reply]), _limiter(fake_clock), POLICY)
    assert await client.generate(USER) is reply
    assert client.name == "fake"


async def test_wrapped_client_retries_inner_429(fake_clock: FakeClock) -> None:
    inner = FakeModelClient([RateLimitedError("429", retry_after=5.0), _reply()])
    client = RateLimitedClient(inner, _limiter(fake_clock), POLICY, sleep=fake_clock.sleep)
    await client.generate(USER)
    assert len(inner.calls) == 2
    assert fake_clock.sleeps == [5.0]


async def test_each_retry_attempt_counts_against_the_budget(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock, rpd=10)
    inner = FakeModelClient([RateLimitedError("429", retry_after=1.0), _reply()])
    client = RateLimitedClient(inner, limiter, POLICY, sleep=fake_clock.sleep)
    await client.generate(USER)
    assert limiter.remaining_today() == 8


async def test_wrapped_client_records_usage_after_success(fake_clock: FakeClock) -> None:
    limiter = _limiter(fake_clock)
    usage = Usage(input_tokens=7, output_tokens=3)
    client = RateLimitedClient(FakeModelClient([_reply(usage)]), limiter, POLICY)
    await client.generate(USER)
    assert limiter.total_usage == usage


async def test_wrapped_client_does_not_retry_daily_quota(fake_clock: FakeClock) -> None:
    inner = FakeModelClient([])
    limiter = _limiter(fake_clock, rpd=1)
    await limiter.acquire(1)  # use up the day's only request
    client = RateLimitedClient(inner, limiter, POLICY)
    with pytest.raises(QuotaExhaustedError):
        await client.generate(USER)
    assert inner.calls == []
