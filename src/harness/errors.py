"""Custom exceptions for Harness.

Adapters convert every SDK/HTTP exception into one of these, so the rest of the code
(retry logic especially) can decide what to do by *type*, never by parsing error strings.

Hierarchy::

    HarnessError
    ├── ConfigError
    └── ModelError
        ├── RetryableModelError          # safe to try again after a delay
        │   ├── RateLimitedError         # HTTP 429
        │   ├── ServerError              # HTTP 5xx
        │   ├── ModelTimeoutError        # timed out, connection refused or dropped
        │   └── MalformedToolCallError   # model produced an unusable tool call
        ├── AuthenticationError          # HTTP 401/403: bad or missing key
        ├── InvalidRequestError          # other 4xx: our request is wrong
        └── QuotaExhaustedError          # daily budget used up locally or remotely
"""

from __future__ import annotations


class HarnessError(Exception):
    """Base class for every error Harness raises on purpose."""


class ConfigError(HarnessError):
    """Settings are missing or invalid (e.g. no GEMINI_API_KEY for provider=gemini).

    Raised at startup by ``config.load_settings``; the CLI prints it and exits with code 2.
    """


class ModelError(HarnessError):
    """Base class for failures talking to a model provider."""


class RetryableModelError(ModelError):
    """A transient failure: the same request may succeed if retried later."""


class RateLimitedError(RetryableModelError):
    """The provider rejected the request for rate limiting (HTTP 429).

    Attributes:
        retry_after: Seconds the provider asked us to wait, if it said (e.g. a
            ``Retry-After`` header or Gemini's retry info). ``None`` if unknown, in which
            case the retry logic falls back to its own backoff.
    """

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ServerError(RetryableModelError):
    """The provider failed on its side (HTTP 5xx, e.g. 500/503 "overloaded")."""


class ModelTimeoutError(RetryableModelError):
    """The request timed out, the connection was refused, or it dropped before a
    response arrived (D-3: connection errors are retryable)."""


class MalformedToolCallError(RetryableModelError):
    """The model tried to call a tool but its output could not be used (Gemini's
    ``MALFORMED_FUNCTION_CALL`` and similar). Sampling again usually fixes it, so the
    request is retried like any transient error (D-19)."""


class AuthenticationError(ModelError):
    """The API key is missing, invalid, or lacks permission (HTTP 401/403). Never retry."""


class InvalidRequestError(ModelError):
    """The request itself is wrong (HTTP 400/404/422...): bad model ID, malformed payload,
    unsupported feature. Retrying the same request cannot help."""


class QuotaExhaustedError(ModelError):
    """The daily request budget is used up.

    Raised by the local ``RateLimiter`` *before* sending a request when requests/day is
    exhausted, or by an adapter when the provider reports a daily quota error. Not
    retryable within this run: the Gemini free-tier quota resets at midnight Pacific.
    """


class ToolError(HarnessError):
    """An expected tool failure the model should hear about (file not found, path outside
    the repo, bad arguments).

    Tools raise it; ``ToolRegistry.execute`` catches it and returns an error
    ``ToolResult``, so it never escapes the agent loop.
    """
