"""Shared, request-independent gateway state assembled once at startup."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from redis.asyncio import Redis

from modelgate.api.security import IdentityResolver
from modelgate.budget.budget import BudgetManager
from modelgate.budget.ratelimit import RateLimiter
from modelgate.cache.embedder import Embedder, get_embedder
from modelgate.cache.exact import ExactCache
from modelgate.cache.semantic import SemanticCache
from modelgate.gateway.executor import Executor
from modelgate.providers.registry import Registry, load_registry
from modelgate.resilience.circuit import CircuitBreaker, CircuitConfig
from modelgate.resilience.retry import RetryPolicy
from modelgate.routing.config import RoutingConfig, load_routing_config
from modelgate.routing.router import Router
from modelgate.settings import Settings


@dataclass
class GatewayState:
    settings: Settings
    registry: Registry
    routing: RoutingConfig
    redis: Redis
    breaker: CircuitBreaker
    budgets: BudgetManager
    limiter: RateLimiter
    exact_cache: ExactCache
    semantic_cache: SemanticCache
    embedder: Embedder
    identities: IdentityResolver
    executor: Executor

    def router(self) -> Router:
        return Router(
            registry=self.registry,
            config=self.routing,
            default_reserved_output_tokens=self.settings.budget_reserve_completion_tokens,
        )

    async def aclose(self) -> None:
        await self.registry.aclose()


logger = logging.getLogger(__name__)


def build_state(settings: Settings, redis: Redis) -> GatewayState:
    if settings.semantic_cache_enabled and settings.embedder == "hashing":
        # The hashing embedder measures lexical overlap, not meaning: it scores
        # "capital of Germany" against "capital of France" at ~0.82, above a
        # typical threshold. Serving one answer for the other is a correctness
        # bug, so this combination is for tests only.
        logger.warning(
            "semantic cache is enabled with embedder=hashing. The hashing "
            "embedder is a test fixture: it ranks lexically similar but "
            "semantically different prompts as near-identical and WILL serve "
            "wrong answers. Set MODELGATE_EMBEDDER=fastembed in production."
        )
    registry = load_registry(settings.providers_file)
    routing = load_routing_config(settings.routing_file)
    breaker = CircuitBreaker(
        redis,
        CircuitConfig(
            failure_threshold=settings.circuit_failure_threshold,
            window_s=settings.circuit_window_s,
            open_s=settings.circuit_open_s,
            half_open_max_calls=settings.circuit_half_open_max_calls,
        ),
    )
    retry_policy = RetryPolicy(
        max_attempts=settings.retry_max_attempts,
        base_delay_s=settings.retry_base_delay_s,
        max_delay_s=settings.retry_max_delay_s,
    )
    embedder = get_embedder(settings)
    return GatewayState(
        settings=settings,
        registry=registry,
        routing=routing,
        redis=redis,
        breaker=breaker,
        budgets=BudgetManager(redis),
        limiter=RateLimiter(redis),
        exact_cache=ExactCache(redis, ttl_s=settings.exact_cache_ttl_s),
        semantic_cache=SemanticCache(
            embedder,
            threshold=settings.semantic_similarity_threshold,
            ttl_s=settings.semantic_cache_ttl_s,
            max_prompt_chars=settings.semantic_cache_max_prompt_chars,
        ),
        embedder=embedder,
        identities=IdentityResolver(
            redis,
            default_rpm=settings.default_rate_limit_rpm,
            default_tpm=settings.default_rate_limit_tpm,
        ),
        executor=Executor(
            registry,
            breaker,
            retry_policy,
            request_timeout_s=settings.request_timeout_s,
        ),
    )
