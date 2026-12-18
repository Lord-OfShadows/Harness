"""Tests for harness.models.gemini. Inject a fake genai client; never call the real API."""

import pytest

# --- request translation ---------------------------------------------------------


def test_gemini_maps_system_message_to_system_instruction() -> None:
    pytest.skip("TODO")


def test_gemini_maps_assistant_role_to_model() -> None:
    pytest.skip("TODO")


def test_gemini_encodes_assistant_tool_call_as_function_call_part() -> None:
    pytest.skip("TODO")


def test_gemini_encodes_tool_result_as_function_response_part() -> None:
    pytest.skip("TODO")


def test_gemini_omits_tools_when_none_given() -> None:
    pytest.skip("TODO")


def test_gemini_converts_tool_spec_to_function_declaration() -> None:
    pytest.skip("TODO")


# --- response translation --------------------------------------------------------


def test_gemini_parses_text_response() -> None:
    pytest.skip("TODO")


def test_gemini_stores_thought_signature_in_tool_call_provider_data() -> None:
    pytest.skip("TODO")


def test_gemini_sends_thought_signature_back_on_function_call_part() -> None:
    pytest.skip("TODO")


def test_gemini_thought_signature_survives_json_round_trip_of_message() -> None:
    pytest.skip("TODO")


def test_gemini_parses_function_call_into_tool_call() -> None:
    pytest.skip("TODO")


def test_gemini_generates_tool_call_id_when_missing() -> None:
    pytest.skip("TODO")


def test_gemini_reads_usage_metadata() -> None:
    pytest.skip("TODO")


def test_gemini_handles_missing_usage_metadata() -> None:
    pytest.skip("TODO")


def test_gemini_handles_response_with_no_candidates() -> None:
    pytest.skip("TODO")


def test_gemini_handles_safety_finish_reason() -> None:
    pytest.skip("TODO")


# --- error mapping ---------------------------------------------------------------


def test_gemini_maps_429_to_rate_limited_error() -> None:
    pytest.skip("TODO")


def test_gemini_maps_daily_quota_429_to_quota_exhausted() -> None:
    pytest.skip("TODO")


def test_gemini_maps_5xx_to_server_error() -> None:
    pytest.skip("TODO")


def test_gemini_maps_401_to_authentication_error() -> None:
    pytest.skip("TODO")


def test_gemini_maps_400_to_invalid_request_error() -> None:
    pytest.skip("TODO")


async def test_gemini_generate_never_leaks_sdk_exceptions() -> None:
    pytest.skip("TODO")
