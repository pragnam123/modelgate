"""Redis-backed circuit breaker, shared across gateway workers.

State is derived from a stored `opened_at` timestamp rather than written on a
timer, so no worker needs to own expiry: every worker computes the same state
from the same clock reading. Half-open probes are gated by an atomic counter so
exactly N requests test a recovering provider, not N-per-worker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from redis.asyncio import Redis

State = Literal["closed", "open", "half_open"]

_ACQUIRE_LUA = """
local opened = redis.call('HGET', KEYS[1], 'opened_at')
if not opened then return {'closed', 1} end
local elapsed = tonumber(ARGV[1]) - tonumber(opened)
if elapsed < tonumber(ARGV[2]) then return {'open', 0} end
local probes = redis.call('INCR', KEYS[2])
if probes == 1 then redis.call('PEXPIRE', KEYS[2], ARGV[4]) end
if probes > tonumber(ARGV[3]) then return {'half_open', 0} end
return {'half_open', 1}
"""

_FAILURE_LUA = """
local opened = redis.call('HGET', KEYS[1], 'opened_at')
if opened then
  redis.call('HSET', KEYS[1], 'opened_at', ARGV[1])
  redis.call('PEXPIRE', KEYS[1], ARGV[4])
  redis.call('DEL', KEYS[2])
  redis.call('DEL', KEYS[3])
  return {'open', -1}
end
local fails = redis.call('INCR', KEYS[3])
if fails == 1 then redis.call('PEXPIRE', KEYS[3], ARGV[2]) end
if fails >= tonumber(ARGV[3]) then
  redis.call('HSET', KEYS[1], 'opened_at', ARGV[1])
  redis.call('PEXPIRE', KEYS[1], ARGV[4])
  redis.call('DEL', KEYS[3])
  return {'open', fails}
end
return {'closed', fails}
"""

_SUCCESS_LUA = """
redis.call('DEL', KEYS[1])
redis.call('DEL', KEYS[2])
redis.call('DEL', KEYS[3])
return 1
"""


@dataclass(slots=True)
class CircuitConfig:
    failure_threshold: int = 5
    window_s: int = 60
    open_s: int = 30
    half_open_max_calls: int = 1


@dataclass(slots=True)
class AcquireResult:
    state: State
    allowed: bool


class CircuitBreaker:
    def __init__(self, redis: Redis, config: CircuitConfig, *, namespace: str = "cb") -> None:
        self.redis = redis
        self.config = config
        self.namespace = namespace
        self._acquire = redis.register_script(_ACQUIRE_LUA)
        self._failure = redis.register_script(_FAILURE_LUA)
        self._success = redis.register_script(_SUCCESS_LUA)

    # -- key helpers -------------------------------------------------------
    def _state_key(self, key: str) -> str:
        return f"{self.namespace}:{{{key}}}:state"

    def _probe_key(self, key: str) -> str:
        return f"{self.namespace}:{{{key}}}:probes"

    def _fail_key(self, key: str) -> str:
        return f"{self.namespace}:{{{key}}}:fails"

    def _keys(self, key: str) -> list[str]:
        return [self._state_key(key), self._probe_key(key), self._fail_key(key)]

    @property
    def _probe_ttl_ms(self) -> int:
        """Probe slots must outlive a single acquire.

        PEXPIRE with 0 deletes the key outright, so a short (or zero) open
        window would reset the probe counter between calls and let every
        caller through as a "first" probe. One second is the floor.
        """
        return max(1_000, self.config.open_s * 1_000)

    @property
    def _state_ttl_ms(self) -> int:
        # Outlive the open window plus the half-open probing period so a stale
        # entry cannot pin a provider off permanently if no traffic arrives.
        return (self.config.open_s * 2 + self.config.window_s) * 1000

    async def _now_ms(self) -> int:
        seconds, microseconds = await self.redis.time()
        return int(seconds) * 1000 + int(microseconds) // 1000

    # -- public API --------------------------------------------------------
    async def peek(self, key: str) -> State:
        """Read state without consuming a half-open probe."""
        opened = await self.redis.hget(self._state_key(key), "opened_at")
        if opened is None:
            return "closed"
        elapsed = await self._now_ms() - int(opened)
        return "open" if elapsed < self.config.open_s * 1000 else "half_open"

    async def peek_many(self, keys: list[str]) -> dict[str, State]:
        if not keys:
            return {}
        now = await self._now_ms()
        pipe = self.redis.pipeline()
        for key in keys:
            pipe.hget(self._state_key(key), "opened_at")
        raw = await pipe.execute()
        states: dict[str, State] = {}
        for key, opened in zip(keys, raw, strict=True):
            if opened is None:
                states[key] = "closed"
            else:
                elapsed = now - int(opened)
                states[key] = "open" if elapsed < self.config.open_s * 1000 else "half_open"
        return states

    async def acquire(self, key: str) -> AcquireResult:
        """Ask permission to call. Consumes a probe slot when half-open."""
        now = await self._now_ms()
        state, allowed = await self._acquire(
            keys=[self._state_key(key), self._probe_key(key)],
            args=[
                now,
                self.config.open_s * 1000,
                self.config.half_open_max_calls,
                self._probe_ttl_ms,
            ],
        )
        decoded = state.decode() if isinstance(state, bytes) else str(state)
        return AcquireResult(state=decoded, allowed=bool(int(allowed)))  # type: ignore[arg-type]

    async def record_success(self, key: str) -> None:
        await self._success(keys=self._keys(key), args=[])

    async def record_failure(self, key: str) -> tuple[State, int]:
        now = await self._now_ms()
        state, count = await self._failure(
            keys=self._keys(key),
            args=[
                now,
                self.config.window_s * 1000,
                self.config.failure_threshold,
                self._state_ttl_ms,
            ],
        )
        decoded = state.decode() if isinstance(state, bytes) else str(state)
        return decoded, int(count)  # type: ignore[return-value]

    async def reset(self, key: str) -> None:
        await self.record_success(key)
