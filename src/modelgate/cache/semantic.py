"""Opt-in semantic cache backed by pgvector.

Two invariants this module is responsible for:

1. Isolation. Every lookup is equality-filtered on (tenant_id, model,
   system_hash) *before* the vector comparison, so a nearest neighbour from
   another tenant, another model or another system prompt is not merely
   unlikely - it is not in the candidate set at all.

2. Tool calls are never served from, nor written to, this cache. A tool-call
   response is a request to execute something with specific arguments; serving
   it for a merely-similar prompt would run the wrong call with the wrong
   arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from modelgate.cache.embedder import Embedder
from modelgate.cache.keys import semantic_scope, semantic_text, sha256_hex
from modelgate.db.models import SemanticCacheEntry
from modelgate.schemas.openai import ChatCompletionRequest, ChatCompletionResponse


class SemanticCacheSkipped(Exception):
    """Raised internally when a request is not eligible; carries the reason."""


@dataclass(slots=True)
class SemanticHit:
    response: ChatCompletionResponse
    similarity: float
    entry_id: str


@dataclass(slots=True)
class SemanticDecision:
    eligible: bool
    reason: str


def eligibility(
    request: ChatCompletionRequest, *, enabled: bool, max_prompt_chars: int
) -> SemanticDecision:
    """Whether this request may touch the semantic cache at all."""
    option = request.modelgate.semantic_cache if request.modelgate else None
    if option is False:
        return SemanticDecision(False, "disabled per-request")
    if not enabled and option is not True:
        return SemanticDecision(False, "disabled by configuration")
    if request.wants_tools:
        # Invariant 2, lookup side.
        return SemanticDecision(False, "request declares tools")
    if request.n and request.n > 1:
        return SemanticDecision(False, "n>1 requests want distinct samples")
    text = semantic_text(request)
    if not text:
        return SemanticDecision(False, "no non-system content to embed")
    if len(text) > max_prompt_chars:
        return SemanticDecision(False, f"prompt longer than {max_prompt_chars} chars")
    return SemanticDecision(True, "eligible")


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder,
        *,
        threshold: float = 0.95,
        ttl_s: int = 86400,
        max_prompt_chars: int = 8000,
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_prompt_chars = max_prompt_chars

    async def lookup(
        self,
        session: AsyncSession,
        request: ChatCompletionRequest,
        *,
        tenant_id: str,
        model: str,
        threshold: float | None = None,
    ) -> SemanticHit | None:
        scope = semantic_scope(request, tenant_id=tenant_id, model=model)
        vector = await self.embedder.embed_one(semantic_text(request))
        distance = SemanticCacheEntry.embedding.cosine_distance(vector)

        stmt = (
            select(SemanticCacheEntry, distance.label("distance"))
            .where(
                SemanticCacheEntry.tenant_id == scope["tenant_id"],
                SemanticCacheEntry.model == scope["model"],
                SemanticCacheEntry.system_hash == scope["system_hash"],
                SemanticCacheEntry.expires_at > datetime.now(UTC),
            )
            .order_by(distance)
            .limit(1)
        )
        row = (await session.execute(stmt)).first()
        if row is None:
            return None
        entry, dist = row[0], float(row[1])
        similarity = 1.0 - dist
        if similarity < (self.threshold if threshold is None else threshold):
            return None

        response = ChatCompletionResponse.model_validate(entry.response)
        if response.has_tool_calls:
            # Defence in depth: should be unreachable because store() refuses
            # tool-call responses, but an entry written by an older build must
            # never be served.
            return None
        return SemanticHit(
            response=response, similarity=similarity, entry_id=str(entry.id)
        )

    async def store(
        self,
        session: AsyncSession,
        request: ChatCompletionRequest,
        response: ChatCompletionResponse,
        *,
        tenant_id: str,
        model: str,
    ) -> bool:
        """Returns False when the response is not eligible to be stored."""
        if response.has_tool_calls:
            return False  # Invariant 2, store side.
        text = semantic_text(request)
        if not text:
            return False
        scope = semantic_scope(request, tenant_id=tenant_id, model=model)
        vector = await self.embedder.embed_one(text)
        entry = SemanticCacheEntry(
            tenant_id=scope["tenant_id"],
            model=scope["model"],
            system_hash=scope["system_hash"],
            request_hash=sha256_hex(text),
            embedding=vector,
            response=response.model_dump(mode="json"),
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            expires_at=datetime.now(UTC) + timedelta(seconds=self.ttl_s),
        )
        session.add(entry)
        await session.flush()
        return True

    async def purge_expired(self, session: AsyncSession) -> int:
        result = await session.execute(
            delete(SemanticCacheEntry).where(
                SemanticCacheEntry.expires_at <= datetime.now(UTC)
            )
        )
        return result.rowcount or 0
