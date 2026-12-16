"""Per-tenant spend budgets with atomic reservation.

The problem this solves: N requests arriving at once must not each read the
same "spend so far", each conclude there is room, and collectively blow the
limit. So spend is tracked as two integer counters in Redis - `spent`
(settled) and `reserved` (in flight) - and the admission check plus the
reservation happen inside one Lua script, which Redis executes atomically.

A request therefore:
  1. reserves an upper bound on its cost before calling the provider,
  2. settles the reservation against actual usage afterwards,
  3. or releases it if the call failed.

All amounts are integer micro-USD. Because prices are quoted per 1,000,000
tokens, `tokens x price_per_mtok` is already micro-USD exactly, so no floating
point enters the ledger.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from redis.asyncio import Redis

Period = Literal["daily", "monthly"]

_RESERVE_LUA = """
local spent = tonumber(redis.call('GET', KEYS[1]) or '0')
local reserved = tonumber(redis.call('GET', KEYS[2]) or '0')
local limit = tonumber(ARGV[1])
local est = tonumber(ARGV[2])
if spent + reserved + est > limit then
  return {0, spent, reserved, limit}
end
redis.call('INCRBY', KEYS[2], est)
if redis.call('PTTL', KEYS[2]) < 0 then
  redis.call('PEXPIRE', KEYS[2], ARGV[3])
end
return {1, spent, reserved, limit}
"""

_SETTLE_LUA = """
local remaining = redis.call('DECRBY', KEYS[2], ARGV[1])
if remaining < 0 then
  redis.call('SET', KEYS[2], 0, 'PX', ARGV[3])
  remaining = 0
end
local spent = redis.call('INCRBY', KEYS[1], ARGV[2])
if redis.call('PTTL', KEYS[1]) < 0 then
  redis.call('PEXPIRE', KEYS[1], ARGV[3])
end
return {spent, remaining}
"""

_RELEASE_LUA = """
local remaining = redis.call('DECRBY', KEYS[1], ARGV[1])
if remaining < 0 then
  redis.call('SET', KEYS[1], 0, 'PX', ARGV[2])
  remaining = 0
end
return remaining
"""


def period_key(period: Period, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    if period == "daily":
        return now.strftime("%Y-%m-%d")
    return now.strftime("%Y-%m")


def period_ttl_ms(period: Period, now: datetime | None = None) -> int:
    """Milliseconds until the period ends, plus a day of grace for settlement."""
    now = now or datetime.now(UTC)
    if period == "daily":
        end = now.replace(hour=23, minute=59, second=59, microsecond=0)
    else:
        last_day = calendar.monthrange(now.year, now.month)[1]
        end = now.replace(
            day=last_day, hour=23, minute=59, second=59, microsecond=0
        )
    remaining = max(1, int((end - now).total_seconds()))
    return (remaining + 86400) * 1000


@dataclass(slots=True)
class Reservation:
    """Handle returned by a successful reservation; must be settled or released."""

    tenant_id: str
    period: Period
    period_key: str
    amount_micros: int
    settled: bool = False


@dataclass(slots=True)
class BudgetStatus:
    limit_micros: int | None
    spent_micros: int
    reserved_micros: int

    @property
    def available_micros(self) -> int | None:
        if self.limit_micros is None:
            return None
        return max(0, self.limit_micros - self.spent_micros - self.reserved_micros)


class BudgetExceeded(Exception):
    def __init__(self, status: BudgetStatus, requested_micros: int) -> None:
        self.status = status
        self.requested_micros = requested_micros
        limit = status.limit_micros or 0
        super().__init__(
            f"budget exceeded: {status.spent_micros} spent + "
            f"{status.reserved_micros} reserved + {requested_micros} requested "
            f"> {limit} limit (micro-USD)"
        )


class BudgetManager:
    def __init__(self, redis: Redis, *, namespace: str = "budget") -> None:
        self.redis = redis
        self.namespace = namespace
        self._reserve = redis.register_script(_RESERVE_LUA)
        self._settle = redis.register_script(_SETTLE_LUA)
        self._release = redis.register_script(_RELEASE_LUA)

    # -- keys (hash-tagged so all of a tenant's keys share a cluster slot) ---
    def _spent_key(self, tenant_id: str, pkey: str) -> str:
        return f"{self.namespace}:{{{tenant_id}}}:{pkey}:spent"

    def _reserved_key(self, tenant_id: str, pkey: str) -> str:
        return f"{self.namespace}:{{{tenant_id}}}:{pkey}:reserved"

    # -- durability --------------------------------------------------------
    async def seed_if_missing(
        self, tenant_id: str, pkey: str, spent_micros: int, period: Period = "monthly"
    ) -> bool:
        """Restore the settled counter from the durable ledger after a Redis flush.

        SET NX: whichever worker gets there first wins, and a live counter is
        never clobbered by a stale database sum.
        """
        return bool(
            await self.redis.set(
                self._spent_key(tenant_id, pkey),
                spent_micros,
                nx=True,
                px=period_ttl_ms(period),
            )
        )

    async def status(
        self, tenant_id: str, *, limit_micros: int | None, period: Period = "monthly"
    ) -> BudgetStatus:
        pkey = period_key(period)
        spent, reserved = await self.redis.mget(
            self._spent_key(tenant_id, pkey), self._reserved_key(tenant_id, pkey)
        )
        return BudgetStatus(
            limit_micros=limit_micros,
            spent_micros=int(spent or 0),
            reserved_micros=int(reserved or 0),
        )

    # -- the atomic path ----------------------------------------------------
    async def reserve(
        self,
        tenant_id: str,
        estimate_micros: int,
        *,
        limit_micros: int | None,
        period: Period = "monthly",
    ) -> Reservation | None:
        """Reserve `estimate_micros`, or raise BudgetExceeded.

        Returns None when the tenant has no configured limit (unlimited), in
        which case there is nothing to reserve or settle.
        """
        if limit_micros is None:
            return None
        estimate_micros = max(0, int(estimate_micros))
        pkey = period_key(period)
        allowed, spent, reserved, limit = await self._reserve(
            keys=[self._spent_key(tenant_id, pkey), self._reserved_key(tenant_id, pkey)],
            args=[limit_micros, estimate_micros, period_ttl_ms(period)],
        )
        status = BudgetStatus(
            limit_micros=int(limit), spent_micros=int(spent), reserved_micros=int(reserved)
        )
        if not int(allowed):
            raise BudgetExceeded(status, estimate_micros)
        return Reservation(
            tenant_id=tenant_id,
            period=period,
            period_key=pkey,
            amount_micros=estimate_micros,
        )

    async def settle(self, reservation: Reservation | None, actual_micros: int) -> None:
        """Replace the reservation with the real cost."""
        if reservation is None or reservation.settled:
            return
        await self._settle(
            keys=[
                self._spent_key(reservation.tenant_id, reservation.period_key),
                self._reserved_key(reservation.tenant_id, reservation.period_key),
            ],
            args=[
                reservation.amount_micros,
                max(0, int(actual_micros)),
                period_ttl_ms(reservation.period),
            ],
        )
        reservation.settled = True

    async def release(self, reservation: Reservation | None) -> None:
        """Give the reservation back without charging (the call failed)."""
        if reservation is None or reservation.settled:
            return
        await self._release(
            keys=[self._reserved_key(reservation.tenant_id, reservation.period_key)],
            args=[reservation.amount_micros, period_ttl_ms(reservation.period)],
        )
        reservation.settled = True

    async def reset(self, tenant_id: str, period: Period = "monthly") -> None:
        pkey = period_key(period)
        await self.redis.delete(
            self._spent_key(tenant_id, pkey), self._reserved_key(tenant_id, pkey)
        )
