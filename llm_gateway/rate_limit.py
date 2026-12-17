"""Token-bucket rate limiting with an injectable clock.

The bucket is pure in-memory state. The clock is injectable so tests can
advance time deterministically without real sleeps.
"""

from __future__ import annotations

import time
from typing import Callable


class TokenBucket:
    """A classic token bucket.

    Tokens refill continuously at ``refill_per_second`` up to
    ``capacity``. Each ``try_acquire`` consumes tokens if enough are
    available and reports whether the request may proceed.
    """

    def __init__(
        self,
        capacity: float,
        refill_per_second: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        if refill_per_second < 0:
            raise ValueError("refill_per_second must be >= 0")
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self._clock = clock
        self._tokens = float(capacity)
        self._last_refill = clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._last_refill
        if elapsed > 0:
            self._tokens = min(
                self.capacity,
                self._tokens + elapsed * self.refill_per_second,
            )
            self._last_refill = now
        # A clock that moves backwards grants no tokens and does not
        # move the refill watermark backwards.

    @property
    def available_tokens(self) -> float:
        """Tokens currently available, after applying refill."""
        self._refill()
        return self._tokens

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """Consume ``tokens`` if available; return whether it succeeded."""
        if tokens <= 0:
            raise ValueError("tokens to acquire must be > 0")
        self._refill()
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True
        return False

    def time_until_available(self, tokens: float = 1.0) -> float:
        """Seconds until ``tokens`` will be available (0 if already)."""
        if tokens <= 0:
            raise ValueError("tokens must be > 0")
        if tokens > self.capacity:
            return float("inf")
        self._refill()
        if self._tokens >= tokens:
            return 0.0
        if self.refill_per_second == 0:
            return float("inf")
        return (tokens - self._tokens) / self.refill_per_second
