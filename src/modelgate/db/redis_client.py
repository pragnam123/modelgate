"""Shared async Redis client."""

from __future__ import annotations

from redis.asyncio import Redis, from_url

from modelgate.settings import Settings

_client: Redis | None = None


def init_redis(settings: Settings) -> Redis:
    global _client
    if _client is None:
        _client = from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            health_check_interval=30,
        )
    return _client


def get_redis() -> Redis:
    if _client is None:
        raise RuntimeError("Redis not initialised; call init_redis() first")
    return _client


async def close_redis() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
    _client = None
