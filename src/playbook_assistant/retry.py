"""Retry a provider call on rate limits and transient server errors.

One first attempt plus up to three retries, waiting 1 s, 2 s, then 4 s.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

RETRYABLE = {429, 500, 503}
BACKOFF = (1, 2, 4)


class RetriesExhausted(Exception):
    """Every attempt hit a retryable error; the last one is chained as __cause__."""


def call_with_retry(fn: Callable[[], T], sleep: Callable[[float], None]) -> T:
    for attempt in range(len(BACKOFF) + 1):
        try:
            return fn()
        except Exception as exc:  # SDK errors expose the HTTP status as .code
            if getattr(exc, "code", None) not in RETRYABLE:
                raise
            if attempt == len(BACKOFF):
                raise RetriesExhausted(str(exc)) from exc
            sleep(BACKOFF[attempt])
    raise AssertionError("unreachable")
