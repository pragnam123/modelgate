"""API key generation, hashing and tenant resolution.

Keys are never stored in a reversible form: the database holds a SHA-256 hash
and a short non-secret prefix for display. SHA-256 rather than a slow KDF is
deliberate - these are high-entropy random tokens, not user-chosen passwords,
so there is no dictionary to resist, and the check sits on the hot path of
every request.

Resolved identities are cached in Redis (not per-process) so that revoking a
key takes effect across every worker within the cache TTL, and so that
admin writes can invalidate globally.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modelgate.db.models import ApiKey, Budget, Tenant

KEY_PREFIX = "mg_"
AUTH_CACHE_TTL_S = 30


def generate_api_key() -> tuple[str, str, str]:
    """Returns (plaintext, sha256_hex, display_prefix). Plaintext is shown once."""
    secret = secrets.token_hex(24)
    plaintext = f"{KEY_PREFIX}{secret}"
    return plaintext, hash_api_key(plaintext), plaintext[: len(KEY_PREFIX) + 8]


def hash_api_key(plaintext: str) -> str:
    return hashlib.sha256(plaintext.strip().encode("utf-8")).hexdigest()


def keys_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a, b)


@dataclass(slots=True)
class Identity:
    tenant_id: str
    tenant_slug: str
    api_key_id: str
    key_prefix: str
    rate_limit_rpm: int
    rate_limit_tpm: int
    budget_limit_micros: int | None
    budget_period: str = "monthly"

    def to_json(self) -> str:
        return json.dumps(
            {
                "tenant_id": self.tenant_id,
                "tenant_slug": self.tenant_slug,
                "api_key_id": self.api_key_id,
                "key_prefix": self.key_prefix,
                "rate_limit_rpm": self.rate_limit_rpm,
                "rate_limit_tpm": self.rate_limit_tpm,
                "budget_limit_micros": self.budget_limit_micros,
                "budget_period": self.budget_period,
            }
        )

    @classmethod
    def from_json(cls, raw: str) -> Identity:
        return cls(**json.loads(raw))


class AuthError(Exception):
    def __init__(self, message: str, *, status_code: int = 401) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class IdentityResolver:
    redis: Redis
    default_rpm: int = 600
    default_tpm: int = 200_000
    cache_ttl_s: int = AUTH_CACHE_TTL_S
    namespace: str = field(default="auth")

    def _cache_key(self, key_hash: str) -> str:
        return f"{self.namespace}:{key_hash}"

    async def invalidate(self, key_hash: str) -> None:
        await self.redis.delete(self._cache_key(key_hash))

    async def resolve(self, session: AsyncSession, plaintext: str) -> Identity:
        if not plaintext or not plaintext.startswith(KEY_PREFIX):
            raise AuthError("malformed API key")
        key_hash = hash_api_key(plaintext)

        cached = await self.redis.get(self._cache_key(key_hash))
        if cached == "__revoked__":
            raise AuthError("API key has been revoked")
        if cached:
            return Identity.from_json(cached)

        stmt = (
            select(ApiKey, Tenant)
            .join(Tenant, Tenant.id == ApiKey.tenant_id)
            .where(ApiKey.key_hash == key_hash)
        )
        row = (await session.execute(stmt)).first()
        if row is None:
            # Constant-time comparison against a decoy keeps the timing of an
            # unknown key indistinguishable from a known-but-wrong one.
            keys_equal(key_hash, "0" * 64)
            raise AuthError("invalid API key")

        api_key: ApiKey = row[0]
        tenant: Tenant = row[1]
        if api_key.revoked_at is not None:
            await self.redis.set(
                self._cache_key(key_hash), "__revoked__", ex=self.cache_ttl_s
            )
            raise AuthError("API key has been revoked")

        budget = (
            await session.execute(
                select(Budget).where(Budget.tenant_id == tenant.id).limit(1)
            )
        ).scalar_one_or_none()

        identity = Identity(
            tenant_id=str(tenant.id),
            tenant_slug=tenant.slug,
            api_key_id=str(api_key.id),
            key_prefix=api_key.key_prefix,
            rate_limit_rpm=api_key.rate_limit_rpm or self.default_rpm,
            rate_limit_tpm=api_key.rate_limit_tpm or self.default_tpm,
            budget_limit_micros=budget.limit_micros if budget else None,
            budget_period=budget.period if budget else "monthly",
        )
        await self.redis.set(
            self._cache_key(key_hash), identity.to_json(), ex=self.cache_ttl_s
        )
        return identity


def extract_bearer(authorization: str | None, x_api_key: str | None) -> str:
    """Accepts `Authorization: Bearer ...` (OpenAI style) or `X-API-Key: ...`."""
    if authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return authorization.strip()
    if x_api_key:
        return x_api_key.strip()
    raise AuthError("missing API key: send Authorization: Bearer <key>")
