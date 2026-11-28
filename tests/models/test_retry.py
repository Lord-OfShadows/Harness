"""Tests for harness.models.retry. Use FakeClock.sleep / a fixed rng; never real sleeps."""

import pytest

# --- compute_backoff -------------------------------------------------------------


def test_backoff_doubles_cap_each_attempt_with_rng_at_max() -> None:
    pytest.skip("TODO")


def test_backoff_is_zero_when_rng_returns_zero() -> None:
    pytest.skip("TODO")


def test_backoff_never_exceeds_max_delay() -> None:
    pytest.skip("TODO")


def test_backoff_huge_attempt_does_not_overflow() -> None:
    pytest.skip("TODO")


def test_backoff_rejects_attempt_below_one() -> None:
    pytest.skip("TODO")


# --- is_retryable ----------------------------------------------------------------


def test_rate_limited_server_and_timeout_errors_are_retryable() -> None:
    pytest.skip("TODO")


def test_auth_invalid_request_and_quota_errors_are_not_retryable() -> None:
    pytest.skip("TODO")


def test_non_harness_exceptions_are_not_retryable() -> None:
    pytest.skip("TODO")


# --- retry_async -----------------------------------------------------------------


async def test_returns_immediately_on_first_success_without_sleeping() -> None:
    pytest.skip("TODO")


async def test_retries_on_429_then_succeeds() -> None:
    pytest.skip("TODO")


async def test_retries_on_503_then_succeeds() -> None:
    pytest.skip("TODO")


async def test_does_not_retry_400() -> None:
    pytest.skip("TODO")


async def test_does_not_retry_quota_exhausted() -> None:
    pytest.skip("TODO")


async def test_gives_up_after_max_attempts_and_reraises_last_error() -> None:
    pytest.skip("TODO")


async def test_honours_retry_after_instead_of_computed_backoff() -> None:
    pytest.skip("TODO")


async def test_calls_fn_afresh_each_attempt() -> None:
    pytest.skip("TODO")


async def test_rejects_policy_with_zero_attempts() -> None:
    pytest.skip("TODO")
