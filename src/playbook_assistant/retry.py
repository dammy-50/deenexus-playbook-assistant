"""Retry a provider call on rate limits and transient server errors.

One first attempt plus up to three retries, waiting 5 s, 20 s, then 60 s, so a
free-tier per-minute quota has reset before the final attempt. A caller with a person
waiting (the public demo) passes a shorter schedule.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")

RETRYABLE = {429, 500, 503}
BACKOFF = (5, 20, 60)  # the last wait outlasts a per-minute quota window


class RetriesExhausted(Exception):
    """Every attempt hit a retryable error; the last one is chained as __cause__."""


def call_with_retry(fn: Callable[[], T], sleep: Callable[[float], None],
                    backoff: Sequence[float] = BACKOFF) -> T:
    for attempt in range(len(backoff) + 1):
        try:
            return fn()
        except Exception as exc:  # SDK errors expose the HTTP status as .code
            if getattr(exc, "code", None) not in RETRYABLE:
                raise
            if attempt == len(backoff):
                raise RetriesExhausted(str(exc)) from exc
            sleep(backoff[attempt])
    raise AssertionError("unreachable")
