"""Custom exceptions for Harness."""

from __future__ import annotations


class HarnessError(Exception):
    """Base class for every error Harness raises on purpose."""


class ConfigError(HarnessError):
    """Settings are missing or invalid (e.g. no GEMINI_API_KEY for provider=gemini)."""


class McpError(HarnessError):
    """An MCP server answered a request with a JSON-RPC error object.

    ``code`` is the JSON-RPC error code (e.g. -32601 "Method not found").
    """

    def __init__(self, message: str, *, code: int) -> None:
        super().__init__(message)
        self.code = code


class McpConnectionError(HarnessError):
    """The MCP server can't be reached: it failed to start, exited, closed its stdout,
    sent something that isn't JSON-RPC, or didn't answer in time."""


class TraceError(HarnessError):
    """A trace file is missing, unreadable or not in the expected format."""


class ModelError(HarnessError):
    """Base class for failures talking to a model provider."""


class RetryableModelError(ModelError):
    """A transient failure: the same request may succeed if retried later."""


class RateLimitedError(RetryableModelError):
    """The provider rejected the request for rate limiting (HTTP 429)."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ServerError(RetryableModelError):
    """The provider failed on its side (HTTP 5xx, e.g. 500/503 "overloaded")."""


class ModelTimeoutError(RetryableModelError):
    """The request timed out, the connection was refused, or it dropped before a response arrived
    (D-3: connection errors are retryable).
    """


class MalformedToolCallError(RetryableModelError):
    """The model tried to call a tool but its output could not be used (Gemini's
    ``MALFORMED_FUNCTION_CALL`` and similar).
    """


class AuthenticationError(ModelError):
    """The API key is missing, invalid, or lacks permission (HTTP 401/403). Never retry."""


class InvalidRequestError(ModelError):
    """The request itself is wrong (HTTP 400/404/422...): bad model ID, malformed payload,
    unsupported feature. Retrying the same request cannot help.
    """


class QuotaExhaustedError(ModelError):
    """The daily request budget is used up."""


class ToolError(HarnessError):
    """An expected tool failure the model should hear about (file not found, path outside the
    repo, bad arguments).
    """
