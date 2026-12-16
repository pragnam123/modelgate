"""Exact-match response cache in Redis."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass

from redis.asyncio import Redis

from modelgate.cache.keys import exact_cache_key
from modelgate.schemas.openai import ChatCompletionRequest, ChatCompletionResponse


@dataclass(slots=True)
class CachedResponse:
    response: ChatCompletionResponse
    key: str


class ExactCache:
    def __init__(self, redis: Redis, *, ttl_s: int = 3600, namespace: str = "exact") -> None:
        self.redis = redis
        self.ttl_s = ttl_s
        self.namespace = namespace

    def key_for(self, request: ChatCompletionRequest, *, tenant_id: str, model: str) -> str:
        return exact_cache_key(request, tenant_id=tenant_id, model=model)

    def _redis_key(self, digest: str) -> str:
        return f"{self.namespace}:{digest}"

    async def get(
        self, request: ChatCompletionRequest, *, tenant_id: str, model: str
    ) -> CachedResponse | None:
        digest = self.key_for(request, tenant_id=tenant_id, model=model)
        raw = await self.redis.get(self._redis_key(digest))
        if raw is None:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            await self.redis.delete(self._redis_key(digest))
            return None
        response = ChatCompletionResponse.model_validate(data)
        # A replay is a distinct completion from the client's point of view.
        response.id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        response.created = int(time.time())
        return CachedResponse(response=response, key=digest)

    async def set(
        self,
        request: ChatCompletionRequest,
        response: ChatCompletionResponse,
        *,
        tenant_id: str,
        model: str,
        ttl_s: int | None = None,
    ) -> str:
        digest = self.key_for(request, tenant_id=tenant_id, model=model)
        await self.redis.set(
            self._redis_key(digest),
            response.model_dump_json(),
            ex=ttl_s if ttl_s is not None else self.ttl_s,
        )
        return digest

    async def invalidate(self, digest: str) -> None:
        await self.redis.delete(self._redis_key(digest))
