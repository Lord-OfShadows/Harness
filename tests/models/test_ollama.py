"""Tests for harness.models.ollama. Use httpx.MockTransport; never need Ollama running."""

import pytest

# --- request translation ---------------------------------------------------------


async def test_ollama_posts_to_api_chat_with_stream_false() -> None:
    pytest.skip("TODO")


def test_ollama_converts_messages_with_roles() -> None:
    pytest.skip("TODO")


def test_ollama_encodes_tool_call_arguments_as_dict() -> None:
    pytest.skip("TODO")


async def test_ollama_omits_tools_key_when_no_tools() -> None:
    pytest.skip("TODO")


# --- response translation --------------------------------------------------------


def test_ollama_parses_text_response() -> None:
    pytest.skip("TODO")


def test_ollama_parses_tool_calls_and_generates_ids() -> None:
    pytest.skip("TODO")


def test_ollama_reads_prompt_eval_count_and_eval_count_as_usage() -> None:
    pytest.skip("TODO")


def test_ollama_handles_missing_token_counts() -> None:
    pytest.skip("TODO")


def test_ollama_raises_model_error_on_malformed_body() -> None:
    pytest.skip("TODO")


# --- error mapping ---------------------------------------------------------------


async def test_ollama_connection_refused_raises_retryable_error_naming_host() -> None:
    pytest.skip("TODO")


async def test_ollama_timeout_raises_model_timeout_error() -> None:
    pytest.skip("TODO")


async def test_ollama_404_model_not_pulled_raises_invalid_request() -> None:
    pytest.skip("TODO")


async def test_ollama_5xx_raises_server_error() -> None:
    pytest.skip("TODO")


# --- lifecycle -------------------------------------------------------------------


async def test_ollama_aclose_closes_owned_client_only() -> None:
    pytest.skip("TODO")


async def test_ollama_aclose_is_idempotent() -> None:
    pytest.skip("TODO")
