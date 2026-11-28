"""Tests for harness.models.ratelimit. Drive time with the ``fake_clock`` fixture."""

import pytest

# --- RateLimiter -----------------------------------------------------------------


def test_rejects_non_positive_limits() -> None:
    pytest.skip("TODO")


async def test_acquire_does_not_wait_when_under_all_limits() -> None:
    pytest.skip("TODO")


async def test_acquire_blocks_when_rpm_exhausted_until_window_slides() -> None:
    pytest.skip("TODO")


async def test_acquire_blocks_when_tpm_would_be_exceeded() -> None:
    pytest.skip("TODO")


async def test_old_requests_leave_the_window_after_60_seconds() -> None:
    pytest.skip("TODO")


async def test_raises_quota_exhausted_when_daily_limit_hit() -> None:
    pytest.skip("TODO")


async def test_request_larger_than_tpm_is_handled_as_documented() -> None:
    pytest.skip("TODO")


async def test_rejects_negative_token_estimate() -> None:
    pytest.skip("TODO")


async def test_concurrent_acquires_never_exceed_rpm() -> None:
    pytest.skip("TODO")


def test_record_replaces_estimate_with_actual_tokens() -> None:
    pytest.skip("TODO")


def test_record_keeps_estimate_when_usage_unknown() -> None:
    pytest.skip("TODO")


def test_total_usage_sums_all_recorded_calls() -> None:
    pytest.skip("TODO")


def test_remaining_today_counts_down_and_never_goes_negative() -> None:
    pytest.skip("TODO")


# --- RateLimitedClient -----------------------------------------------------------


async def test_wrapped_client_returns_inner_response() -> None:
    pytest.skip("TODO")


async def test_wrapped_client_retries_inner_429() -> None:
    pytest.skip("TODO")


async def test_each_retry_attempt_counts_against_the_budget() -> None:
    pytest.skip("TODO")


async def test_wrapped_client_records_usage_after_success() -> None:
    pytest.skip("TODO")
