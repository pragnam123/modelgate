"""Shared fixtures.

Tests run against real PostgreSQL (with pgvector) and real Redis, not fakes.
The point of this suite is to prove behaviour that only appears under real
concurrency and real SQL - atomic budget reservation, vector-scoped cache
isolation - and an in-memory double would prove none of it.

No paid API key is needed: all model traffic goes to FakeProvider.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from redis.asyncio import Redis, from_url
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from modelgate.api.security import generate_api_key
from modelgate.db import session as session_module
from modelgate.db.models import ApiKey, Base, Budget, Tenant
from modelgate.db.session import create_all, dispose_engine, init_engine
from modelgate.providers.registry import Registry, load_registry_from_dict
from modelgate.settings import Settings

TEST_DATABASE_URL = os.environ.get(
    "MODELGATE_TEST_DATABASE_URL",
    "postgresql+asyncpg://postgres@127.0.0.1:5433/modelgate_test",
)
TEST_REDIS_URL = os.environ.get(
    "MODELGATE_TEST_REDIS_URL", "redis://127.0.0.1:6380/15"
)

ALL_TABLES = ", ".join(sorted(Base.metadata.tables))


# --------------------------------------------------------------------------
# settings and schema
# --------------------------------------------------------------------------
@pytest.fixture
def settings_overrides() -> dict[str, Any]:
    """Override in a test module to change gateway configuration."""
    return {}


@pytest.fixture
def settings(
    tmp_path, providers_config: dict[str, Any], settings_overrides: dict[str, Any]
) -> Settings:
    """Per-test settings writing the test's own provider catalogue to disk."""
    import yaml

    providers_file = tmp_path / "providers.yaml"
    providers_file.write_text(yaml.safe_dump(providers_config), encoding="utf-8")
    routing_file = tmp_path / "routing.yaml"
    routing_file.write_text(
        yaml.safe_dump(
            {
                "default_task": "chat",
                "weights": {"cost": 0.35, "latency": 0.25, "quality": 0.40},
                "max_fallbacks": 3,
                "tasks": {
                    "classify": {"weights": {"cost": 0.7, "latency": 0.2, "quality": 0.1}},
                    "code": {"weights": {"cost": 0.15, "latency": 0.15, "quality": 0.7}},
                    "judge": {
                        "weights": {"cost": 0.1, "latency": 0.1, "quality": 0.8},
                        "min_quality": 0.7,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    base: dict[str, Any] = {
        "database_url": TEST_DATABASE_URL,
        "redis_url": TEST_REDIS_URL,
        "providers_file": providers_file,
        "routing_file": routing_file,
        "admin_token": "test-admin-token",
        # Tests exercise the machinery, so keep backoff short and the embedder offline.
        "retry_base_delay_s": 0.001,
        "retry_max_delay_s": 0.01,
        "embedder": "hashing",
        "otel_enabled": False,
    }
    base.update(settings_overrides)
    return Settings(**base)


@pytest.fixture
async def engine(settings: Settings) -> AsyncIterator[AsyncEngine]:
    await dispose_engine()
    created = init_engine(settings)
    await create_all(created)
    async with created.begin() as conn:
        await conn.execute(text(f"TRUNCATE {ALL_TABLES} RESTART IDENTITY CASCADE"))
    yield created
    await dispose_engine()


@pytest.fixture
async def sessionmaker_(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return session_module.get_sessionmaker()


@pytest.fixture
async def session(sessionmaker_) -> AsyncIterator[AsyncSession]:
    async with sessionmaker_() as s:
        yield s


@pytest.fixture
async def redis(settings: Settings) -> AsyncIterator[Redis]:
    client = from_url(settings.redis_url, decode_responses=True)
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()


# --------------------------------------------------------------------------
# provider catalogues
# --------------------------------------------------------------------------
def fake_model(
    name: str,
    alias: str | None = None,
    *,
    context_window: int = 32000,
    input_price: float = 0.10,
    output_price: float = 0.30,
    features: list[str] | None = None,
    quality: float = 0.5,
    latency_ms: int = 100,
) -> dict[str, Any]:
    return {
        "name": name,
        "alias": alias or name,
        "context_window": context_window,
        "max_output_tokens": 2048,
        "input_price_per_mtok": input_price,
        "output_price_per_mtok": output_price,
        "features": features if features is not None else ["streaming", "tools", "json_mode"],
        "quality": quality,
        "typical_latency_ms": latency_ms,
    }


@pytest.fixture
def providers_config() -> dict[str, Any]:
    """Default three-tier catalogue. Override in a test module to change it."""
    return {
        "providers": [
            {
                "name": "cheap",
                "type": "fake",
                "options": {
                    "behavior": {"mode": "echo"},
                    "fault": {"ttft_ms": 1, "chunk_delay_ms": 0, "latency_ms": 1},
                },
                "models": [
                    fake_model("small", input_price=0.05, output_price=0.15,
                               quality=0.40, latency_ms=50)
                ],
            },
            {
                "name": "mid",
                "type": "fake",
                "options": {
                    "behavior": {"mode": "echo"},
                    "fault": {"ttft_ms": 1, "chunk_delay_ms": 0, "latency_ms": 1},
                },
                "models": [
                    fake_model("medium", input_price=0.50, output_price=1.50,
                               quality=0.72, latency_ms=150)
                ],
            },
            {
                "name": "premium",
                "type": "fake",
                "options": {
                    "behavior": {"mode": "echo"},
                    "fault": {"ttft_ms": 1, "chunk_delay_ms": 0, "latency_ms": 1},
                },
                "models": [
                    fake_model("large", input_price=3.0, output_price=15.0,
                               quality=0.95, latency_ms=400)
                ],
            },
        ],
        "virtual_models": {"auto": {}},
    }


@pytest.fixture
def registry(providers_config: dict[str, Any]) -> Registry:
    return load_registry_from_dict(providers_config)


# --------------------------------------------------------------------------
# app and clients
# --------------------------------------------------------------------------
@pytest.fixture
async def app(settings: Settings, engine: AsyncEngine, redis: Redis):
    from modelgate.main import create_app

    application = create_app(settings)
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
async def client(app) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as c:
        yield c


@pytest.fixture
def admin_headers(settings: Settings) -> dict[str, str]:
    return {"X-Admin-Token": settings.admin_token or ""}


# --------------------------------------------------------------------------
# tenants and keys
# --------------------------------------------------------------------------
class TenantHandle:
    def __init__(self, tenant_id: str, slug: str, api_key: str) -> None:
        self.id = tenant_id
        self.slug = slug
        self.api_key = api_key

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}


async def make_tenant(
    sessionmaker_,
    slug: str,
    *,
    budget_micros: int | None = None,
    rpm: int | None = None,
    tpm: int | None = None,
) -> TenantHandle:
    plaintext, key_hash, prefix = generate_api_key()
    async with sessionmaker_() as s:
        tenant = Tenant(slug=slug, name=slug.title())
        s.add(tenant)
        await s.flush()
        s.add(
            ApiKey(
                tenant_id=tenant.id,
                key_hash=key_hash,
                key_prefix=prefix,
                name="test",
                rate_limit_rpm=rpm,
                rate_limit_tpm=tpm,
            )
        )
        if budget_micros is not None:
            s.add(
                Budget(
                    tenant_id=tenant.id, period="monthly", limit_micros=budget_micros
                )
            )
        await s.commit()
        return TenantHandle(str(tenant.id), slug, plaintext)


@pytest.fixture
async def tenant(sessionmaker_) -> TenantHandle:
    return await make_tenant(sessionmaker_, "acme")


@pytest.fixture
async def other_tenant(sessionmaker_) -> TenantHandle:
    return await make_tenant(sessionmaker_, "globex")


@pytest.fixture
def tenant_factory(sessionmaker_):
    async def factory(slug: str, **kwargs: Any) -> TenantHandle:
        return await make_tenant(sessionmaker_, slug, **kwargs)

    return factory


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def chat_body(content: str = "hello", **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": extra.pop("model", "auto"),
        "messages": extra.pop("messages", [{"role": "user", "content": content}]),
    }
    body.update(extra)
    return body


async def read_sse(response: httpx.Response) -> list[str]:
    payloads: list[str] = []
    async for line in response.aiter_lines():
        if line.startswith("data: "):
            payloads.append(line[6:])
    return payloads
