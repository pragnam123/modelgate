"""Per-key rate limiting: requests/minute and tokens/minute.

Uses the weighted two-bucket sliding window: the count from the previous
fixed window is scaled by how much of it still falls inside the trailing
minute and added to the current window. One Redis round trip, no sorted-set
of timestamps per key, and no burst doubling at window boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

from redis.asyncio import Redis

_LIMIT_LUA = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local previous = tonumber(redis.call('GET', KEYS[2]) or '0')
local limit = tonumber(ARGV[1])
local cost = tonumber(ARGV[2])
local window_ms = tonumber(ARGV[3])
local elapsed_ms = tonumber(ARGV[4])
local weight = 1.0 - (elapsed_ms / window_ms)
if weight < 0 then weight = 0 end
local estimate = current + (previous * weight)
if estimate + cost > limit then
  return {0, math.floor(estimate), limit}
end
local updated = redis.call('INCRBY', KEYS[1], cost)
if updated == cost then
  redis.call('PEXPIRE', KEYS[1], window_ms * 2)
end
return {1, math.floor(estimate + cost), limit}
"""


@dataclass(slots=True)
class RateLimitResult:
    allowed: bool
    used: int
    limit: int
    dimension: str

    @property
    def retry_after_s(self) -> int:
        return 60


class RateLimitExceeded(Exception):
    def __init__(self, result: RateLimitResult) -> None:
        self.result = result
        super().__init__(
            f"rate limit exceeded on {result.dimension}: "
            f"{result.used}/{result.limit} per minute"
        )


class RateLimiter:
    WINDOW_MS = 60_000

    def __init__(self, redis: Redis, *, namespace: str = "rl") -> None:
        self.redis = redis
        self.namespace = namespace
        self._check = redis.register_script(_LIMIT_LUA)

    async def _now_ms(self) -> int:
        seconds, microseconds = await self.redis.time()
        return int(seconds) * 1000 + int(microseconds) // 1000

    def _keys(self, subject: str, dimension: str, bucket: int) -> list[str]:
        base = f"{self.namespace}:{{{subject}}}:{dimension}"
        return [f"{base}:{bucket}", f"{base}:{bucket - 1}"]

    async def check(
        self, subject: str, dimension: str, *, limit: int, cost: int = 1
    ) -> RateLimitResult:
        if limit <= 0:
            return RateLimitResult(True, 0, limit, dimension)
        now = await self._now_ms()
        bucket = now // self.WINDOW_MS
        elapsed = now % self.WINDOW_MS
        allowed, used, limit_out = await self._check(
            keys=self._keys(subject, dimension, bucket),
            args=[limit, cost, self.WINDOW_MS, elapsed],
        )
        return RateLimitResult(
            allowed=bool(int(allowed)),
            used=int(used),
            limit=int(limit_out),
            dimension=dimension,
        )

    async def enforce(
        self, subject: str, dimension: str, *, limit: int, cost: int = 1
    ) -> RateLimitResult:
        result = await self.check(subject, dimension, limit=limit, cost=cost)
        if not result.allowed:
            raise RateLimitExceeded(result)
        return result
