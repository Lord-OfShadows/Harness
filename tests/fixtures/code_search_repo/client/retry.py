"""Retrying calls to the master and chunk servers."""

import random
import time


class RetryPolicy:
    """Exponential backoff with full jitter."""

    def __init__(self, attempts: int = 5, base_delay: float = 0.1) -> None:
        self.attempts = attempts
        self.base_delay = base_delay

    def delay(self, attempt: int) -> float:
        """Seconds to wait before the given retry (0-based)."""
        return random.uniform(0, self.base_delay * 2**attempt)


def call_with_retry(fn, policy: RetryPolicy):
    """Call fn until it succeeds or the policy runs out of attempts."""
    for attempt in range(policy.attempts):
        try:
            return fn()
        except ConnectionError:
            if attempt == policy.attempts - 1:
                raise
            time.sleep(policy.delay(attempt))
