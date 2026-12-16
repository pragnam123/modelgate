"""API keys, tenancy and rate limiting."""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy import select

from modelgate.api.security import generate_api_key, hash_api_key
from modelgate.budget.ratelimit import RateLimiter
from modelgate.db.models import ApiKey
from tests.conftest import chat_body

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------
# key handling
# --------------------------------------------------------------------------
def test_generated_keys_are_unique_prefixed_and_hashed() -> None:
    plaintext, digest, prefix = generate_api_key()
    assert plaintext.startswith("mg_")
    assert len(digest) == 64
    assert prefix == plaintext[:11]
    assert digest == hash_api_key(plaintext)
    assert plaintext != generate_api_key()[0]


async def test_plaintext_key_is_never_stored(client, tenant, session) -> None:
    rows = (await session.execute(select(ApiKey))).scalars().all()
    assert rows
    for row in rows:
        assert row.key_hash != tenant.api_key
        assert tenant.api_key not in row.key_prefix
        assert len(row.key_hash) == 64
    # The stored hash matches the key we hold, so authentication works without
    # the plaintext ever being persisted.
    assert any(r.key_hash == hash_api_key(tenant.api_key) for r in rows)


async def test_missing_key_is_rejected(client) -> None:
    response = await client.post("/v1/chat/completions", json=chat_body())
    assert response.status_code == 401
    assert response.json()["error"]["type"] == "authentication_error"


async def test_unknown_key_is_rejected(client) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer mg_deadbeefdeadbeefdeadbeef"},
        json=chat_body(),
    )
    assert response.status_code == 401


async def test_malformed_key_is_rejected(client) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer not-a-modelgate-key"},
        json=chat_body(),
    )
    assert response.status_code == 401
    assert "malformed" in response.json()["error"]["message"]


async def test_x_api_key_header_is_accepted(client, tenant) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers={"X-API-Key": tenant.api_key},
        json=chat_body(),
    )
    assert response.status_code == 200


async def test_revoked_key_is_rejected_immediately(
    client, tenant, admin_headers, session
) -> None:
    assert (
        await client.post(
            "/v1/chat/completions", headers=tenant.headers, json=chat_body()
        )
    ).status_code == 200

    row = (
        await session.execute(
            select(ApiKey).where(ApiKey.key_hash == hash_api_key(tenant.api_key))
        )
    ).scalar_one()
    revoke = await client.delete(f"/admin/keys/{row.id}", headers=admin_headers)
    assert revoke.status_code == 204

    # Revocation invalidates the cached identity, so it takes effect at once
    # rather than after the auth cache TTL.
    after = await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=chat_body()
    )
    assert after.status_code == 401
    assert "revoked" in after.json()["error"]["message"]


# --------------------------------------------------------------------------
# admin surface
# --------------------------------------------------------------------------
async def test_admin_requires_a_token(client) -> None:
    assert (await client.get("/admin/metrics/summary")).status_code == 401


async def test_admin_rejects_a_wrong_token(client) -> None:
    response = await client.get(
        "/admin/metrics/summary", headers={"X-Admin-Token": "wrong"}
    )
    assert response.status_code == 401


async def test_tenant_lifecycle_through_the_admin_api(client, admin_headers) -> None:
    created = await client.post(
        "/admin/tenants", json={"slug": "newco", "name": "New Co"}, headers=admin_headers
    )
    assert created.status_code == 201

    duplicate = await client.post(
        "/admin/tenants", json={"slug": "newco", "name": "Dup"}, headers=admin_headers
    )
    assert duplicate.status_code == 409

    key = await client.post(
        "/admin/tenants/newco/keys", json={"name": "ci"}, headers=admin_headers
    )
    assert key.status_code == 201
    plaintext = key.json()["api_key"]

    listed = await client.get("/admin/tenants/newco/keys", headers=admin_headers)
    assert listed.status_code == 200
    assert "api_key" not in listed.json()[0], "listing must never return key material"

    usable = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {plaintext}"},
        json=chat_body(),
    )
    assert usable.status_code == 200


async def test_budget_can_be_set_and_read(client, admin_headers) -> None:
    await client.post(
        "/admin/tenants", json={"slug": "budgeted", "name": "B"}, headers=admin_headers
    )
    put = await client.put(
        "/admin/tenants/budgeted/budget",
        json={"limit_micros": 250_000, "period": "monthly"},
        headers=admin_headers,
    )
    assert put.status_code == 200
    assert put.json()["available_micros"] == 250_000

    got = await client.get("/admin/tenants/budgeted/budget", headers=admin_headers)
    assert got.json()["limit_micros"] == 250_000


async def test_invalid_tenant_slug_is_rejected(client, admin_headers) -> None:
    response = await client.post(
        "/admin/tenants", json={"slug": "Not A Slug!", "name": "x"}, headers=admin_headers
    )
    assert response.status_code == 422


# --------------------------------------------------------------------------
# rate limiting
# --------------------------------------------------------------------------
async def test_request_rate_limit_returns_429_with_retry_after(
    client, tenant_factory
) -> None:
    handle = await tenant_factory("throttled", rpm=3)
    codes = [
        (
            await client.post(
                "/v1/chat/completions",
                headers=handle.headers,
                # Distinct prompts, so the cache cannot mask the limiter.
                json=chat_body(f"request number {i}"),
            )
        ).status_code
        for i in range(6)
    ]
    assert codes[:3] == [200, 200, 200]
    assert 429 in codes[3:]

    blocked = await client.post(
        "/v1/chat/completions", headers=handle.headers, json=chat_body("one more")
    )
    assert blocked.status_code == 429
    assert blocked.headers["Retry-After"] == "60"
    assert blocked.json()["error"]["code"] == "rpm"


async def test_token_rate_limit_is_enforced_separately(client, tenant_factory) -> None:
    handle = await tenant_factory("token-capped", rpm=1000, tpm=200)
    response = await client.post(
        "/v1/chat/completions",
        headers=handle.headers,
        json=chat_body("x" * 4000, max_tokens=500),
    )
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "tpm"


async def test_rate_limits_are_per_key(client, tenant_factory) -> None:
    first = await tenant_factory("key-a", rpm=2)
    second = await tenant_factory("key-b", rpm=2)
    for _ in range(3):
        await client.post("/v1/chat/completions", headers=first.headers, json=chat_body("a"))
    exhausted = await client.post(
        "/v1/chat/completions", headers=first.headers, json=chat_body("a2")
    )
    assert exhausted.status_code == 429

    unaffected = await client.post(
        "/v1/chat/completions", headers=second.headers, json=chat_body("b")
    )
    assert unaffected.status_code == 200


async def test_limiter_admits_exactly_the_limit_under_concurrency(redis) -> None:
    limiter = RateLimiter(redis)
    results = await asyncio.gather(
        *(limiter.check("subject", "rpm", limit=10, cost=1) for _ in range(40))
    )
    assert sum(1 for r in results if r.allowed) == 10


async def test_zero_limit_means_unlimited(redis) -> None:
    limiter = RateLimiter(redis)
    result = await limiter.check("s", "rpm", limit=0, cost=100)
    assert result.allowed is True
