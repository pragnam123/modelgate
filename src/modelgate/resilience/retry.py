"""Retry with full jitter.

Full jitter (delay uniform in [0, cap]) rather than equal jitter, because it
is the variant that best avoids synchronised retry storms when many gateway
workers see the same upstream failure at the same moment.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TypeVar

from modelgate.providers.base import ProviderError

T = TypeVar("T")


@dataclass(slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.2
    max_delay_s: float = 8.0
    # Injected for tests; defaults to module RNG.
    rng: random.Random = field(default_factory=random.Random)

    def delay_for(self, attempt: int, retry_after_s: float | None = None) -> float:
        """attempt is 1-based: the delay *after* the attempt-th failure."""
        cap = min(self.max_delay_s, self.base_delay_s * (2 ** (attempt - 1)))
        jittered = self.rng.uniform(0.0, cap)
        if retry_after_s is not None:
            # Honour the server's instruction, but never sleep less than it asks.
            return max(retry_after_s, jittered)
        return jittered


@dataclass(slots=True)
class AttemptRecord:
    attempt: int
    error_kind: str
    message: str
    delay_s: float


async def retry_async[T](
    operation: Callable[[int], Awaitable[T]],
    policy: RetryPolicy,
    *,
    on_attempt_failed: Callable[[AttemptRecord], None] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[T, int]:
    """Run `operation`, retrying retryable ProviderErrors. Returns (value, attempts)."""
    last: ProviderError | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await operation(attempt), attempt
        except ProviderError as exc:
            last = exc
            if not exc.retryable or attempt == policy.max_attempts:
                raise
            delay = policy.delay_for(attempt, exc.retry_after_s)
            if on_attempt_failed:
                on_attempt_failed(
                    AttemptRecord(
                        attempt=attempt,
                        error_kind=exc.kind,
                        message=str(exc),
                        delay_s=delay,
                    )
                )
            await sleep(delay)
    assert last is not None  # unreachable: loop either returns or raises
    raise last
