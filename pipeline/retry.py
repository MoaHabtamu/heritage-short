"""Retry policy with exponential backoff, jitter, and Retry-After handling."""

from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")


class TransientError(RuntimeError):
    """Retryable error (HTTP 429, 5xx, network timeout)."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class PermanentError(RuntimeError):
    """Non-retryable error (400, 401, 403, safety refusal, daily quota exhausted)."""


def call_with_retry(
    fn: Callable[[int], T],
    *,
    max_attempts: int = 3,
    base_delay_s: float = 2.0,
    max_delay_s: float = 65.0,
    on_retry: Callable[[int, Exception, float], None] | None = None,
) -> T:
    """Invoke `fn(attempt)` up to `max_attempts` on TransientError; fail fast on PermanentError."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(attempt)
        except PermanentError:
            raise
        except TransientError as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            if exc.retry_after_s is not None:
                delay = min(max(exc.retry_after_s, 0.5), max_delay_s)
            else:
                delay = min(base_delay_s * (2 ** (attempt - 1)), max_delay_s)
            sleep_s = delay + random.uniform(0.0, delay * 0.25)
            if on_retry is not None:
                on_retry(attempt, exc, sleep_s)
            time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc
