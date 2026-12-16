"""Tenant, key and budget administration, plus the metrics the dashboard reads.

Every route requires MODELGATE_ADMIN_TOKEN. The metrics endpoints expose spend
and prompt metadata, so they are not public even though the dashboard is a
static page.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import Integer, case, cast, func, select

from modelgate.api.deps import AdminDep, SessionDep, StateDep
from modelgate.api.security import generate_api_key
from modelgate.budget.budget import period_key
from modelgate.db.models import (
    ApiKey,
    Budget,
    EvalRun,
    ProviderHealthEvent,
    RequestTrace,
    Tenant,
    UsageRecord,
)

router = APIRouter()


# --------------------------------------------------------------------------
# payloads
# --------------------------------------------------------------------------
class TenantCreate(BaseModel):
    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    name: str


class TenantOut(BaseModel):
    id: str
    slug: str
    name: str


# The rate-limit columns are 32-bit integers; bound the input so an oversized
# value is a 422 about the field rather than a 500 from the database driver.
INT32_MAX = 2_147_483_647


class KeyCreate(BaseModel):
    name: str = Field(default="default", max_length=255)
    rate_limit_rpm: int | None = Field(default=None, ge=0, le=INT32_MAX)
    rate_limit_tpm: int | None = Field(default=None, ge=0, le=INT32_MAX)


class KeyOut(BaseModel):
    id: str
    key_prefix: str
    name: str
    revoked: bool


class KeyCreated(KeyOut):
    api_key: str = Field(description="Shown once; only a SHA-256 hash is stored")


class BudgetIn(BaseModel):
    limit_micros: int = Field(ge=0, description="Spend cap in micro-USD")
    period: Literal["daily", "monthly"] = "monthly"


class BudgetOut(BaseModel):
    period: str
    limit_micros: int
    spent_micros: int
    reserved_micros: int
    available_micros: int


# --------------------------------------------------------------------------
# tenants and keys
# --------------------------------------------------------------------------
async def _tenant_or_404(session: SessionDep, slug: str) -> Tenant:
    tenant = (
        await session.execute(select(Tenant).where(Tenant.slug == slug))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=404, detail=f"unknown tenant: {slug}")
    return tenant


@router.post("/tenants", response_model=TenantOut, status_code=201)
async def create_tenant(
    payload: TenantCreate, session: SessionDep, _: AdminDep
) -> TenantOut:
    existing = (
        await session.execute(select(Tenant).where(Tenant.slug == payload.slug))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail="tenant slug already exists")
    tenant = Tenant(slug=payload.slug, name=payload.name)
    session.add(tenant)
    await session.commit()
    return TenantOut(id=str(tenant.id), slug=tenant.slug, name=tenant.name)


@router.get("/tenants", response_model=list[TenantOut])
async def list_tenants(session: SessionDep, _: AdminDep) -> list[TenantOut]:
    rows = (await session.execute(select(Tenant).order_by(Tenant.slug))).scalars().all()
    return [TenantOut(id=str(t.id), slug=t.slug, name=t.name) for t in rows]


@router.post("/tenants/{slug}/keys", response_model=KeyCreated, status_code=201)
async def create_key(
    slug: str, payload: KeyCreate, session: SessionDep, _: AdminDep
) -> KeyCreated:
    tenant = await _tenant_or_404(session, slug)
    plaintext, key_hash, prefix = generate_api_key()
    api_key = ApiKey(
        tenant_id=tenant.id,
        key_hash=key_hash,
        key_prefix=prefix,
        name=payload.name,
        rate_limit_rpm=payload.rate_limit_rpm,
        rate_limit_tpm=payload.rate_limit_tpm,
    )
    session.add(api_key)
    await session.commit()
    return KeyCreated(
        id=str(api_key.id),
        key_prefix=prefix,
        name=api_key.name,
        revoked=False,
        api_key=plaintext,
    )


@router.get("/tenants/{slug}/keys", response_model=list[KeyOut])
async def list_keys(slug: str, session: SessionDep, _: AdminDep) -> list[KeyOut]:
    tenant = await _tenant_or_404(session, slug)
    rows = (
        (
            await session.execute(
                select(ApiKey)
                .where(ApiKey.tenant_id == tenant.id)
                .order_by(ApiKey.created_at)
            )
        )
        .scalars()
        .all()
    )
    return [
        KeyOut(
            id=str(k.id),
            key_prefix=k.key_prefix,
            name=k.name,
            revoked=k.revoked_at is not None,
        )
        for k in rows
    ]


@router.delete("/keys/{key_id}", status_code=204)
async def revoke_key(
    key_id: str, session: SessionDep, state: StateDep, _: AdminDep
) -> None:
    try:
        parsed = uuid.UUID(key_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="malformed key id") from exc
    api_key = (
        await session.execute(select(ApiKey).where(ApiKey.id == parsed))
    ).scalar_one_or_none()
    if api_key is None:
        raise HTTPException(status_code=404, detail="unknown key")
    api_key.revoked_at = datetime.now(UTC)
    await session.commit()
    # Drop the cached identity so revocation is effective immediately on every
    # worker, not after the auth cache TTL.
    await state.identities.invalidate(api_key.key_hash)


# --------------------------------------------------------------------------
# budgets
# --------------------------------------------------------------------------
@router.put("/tenants/{slug}/budget", response_model=BudgetOut)
async def set_budget(
    slug: str, payload: BudgetIn, session: SessionDep, state: StateDep, _: AdminDep
) -> BudgetOut:
    tenant = await _tenant_or_404(session, slug)
    budget = (
        await session.execute(
            select(Budget).where(
                Budget.tenant_id == tenant.id, Budget.period == payload.period
            )
        )
    ).scalar_one_or_none()
    if budget is None:
        budget = Budget(
            tenant_id=tenant.id, period=payload.period, limit_micros=payload.limit_micros
        )
        session.add(budget)
    else:
        budget.limit_micros = payload.limit_micros
    await session.commit()

    # Cached identities carry the old limit; clear them for this tenant's keys.
    key_hashes = (
        (
            await session.execute(
                select(ApiKey.key_hash).where(ApiKey.tenant_id == tenant.id)
            )
        )
        .scalars()
        .all()
    )
    for key_hash in key_hashes:
        await state.identities.invalidate(key_hash)

    status = await state.budgets.status(
        str(tenant.id), limit_micros=payload.limit_micros, period=payload.period
    )
    return BudgetOut(
        period=payload.period,
        limit_micros=payload.limit_micros,
        spent_micros=status.spent_micros,
        reserved_micros=status.reserved_micros,
        available_micros=status.available_micros or 0,
    )


@router.get("/tenants/{slug}/budget", response_model=BudgetOut)
async def get_budget(
    slug: str, session: SessionDep, state: StateDep, _: AdminDep
) -> BudgetOut:
    tenant = await _tenant_or_404(session, slug)
    budget = (
        await session.execute(select(Budget).where(Budget.tenant_id == tenant.id).limit(1))
    ).scalar_one_or_none()
    if budget is None:
        raise HTTPException(status_code=404, detail="no budget configured for tenant")
    status = await state.budgets.status(
        str(tenant.id), limit_micros=budget.limit_micros, period=budget.period
    )
    return BudgetOut(
        period=budget.period,
        limit_micros=budget.limit_micros,
        spent_micros=status.spent_micros,
        reserved_micros=status.reserved_micros,
        available_micros=status.available_micros or 0,
    )


# --------------------------------------------------------------------------
# metrics for the dashboard
# --------------------------------------------------------------------------
def _since(days: int) -> datetime:
    return datetime.now(UTC) - timedelta(days=days)


@router.get("/metrics/summary")
async def metrics_summary(
    session: SessionDep, _: AdminDep, days: Annotated[int, Query(ge=1, le=90)] = 7
) -> dict[str, Any]:
    since = _since(days)
    hit = case((RequestTrace.cache_status != "miss", 1), else_=0)
    row = (
        await session.execute(
            select(
                func.count(RequestTrace.id).label("requests"),
                func.coalesce(func.sum(RequestTrace.cost_micros), 0).label("spend"),
                func.coalesce(func.sum(RequestTrace.prompt_tokens), 0).label("prompt_tokens"),
                func.coalesce(
                    func.sum(RequestTrace.completion_tokens), 0
                ).label("completion_tokens"),
                func.coalesce(func.sum(cast(hit, Integer)), 0).label("cache_hits"),
                func.coalesce(func.sum(RequestTrace.fallback_count), 0).label("fallbacks"),
                func.coalesce(
                    func.sum(case((RequestTrace.status_code >= 400, 1), else_=0)), 0
                ).label("errors"),
                func.percentile_cont(0.5)
                .within_group(RequestTrace.latency_ms)
                .label("p50"),
                func.percentile_cont(0.95)
                .within_group(RequestTrace.latency_ms)
                .label("p95"),
                func.percentile_cont(0.99)
                .within_group(RequestTrace.latency_ms)
                .label("p99"),
            ).where(RequestTrace.created_at >= since)
        )
    ).one()
    requests = int(row.requests or 0)
    return {
        "window_days": days,
        "requests": requests,
        "spend_micros": int(row.spend or 0),
        "spend_usd": round(int(row.spend or 0) / 1_000_000, 6),
        "prompt_tokens": int(row.prompt_tokens or 0),
        "completion_tokens": int(row.completion_tokens or 0),
        "cache_hits": int(row.cache_hits or 0),
        "cache_hit_rate": round(int(row.cache_hits or 0) / requests, 4) if requests else 0.0,
        "fallbacks": int(row.fallbacks or 0),
        "errors": int(row.errors or 0),
        "error_rate": round(int(row.errors or 0) / requests, 4) if requests else 0.0,
        "latency_ms": {
            "p50": int(row.p50 or 0),
            "p95": int(row.p95 or 0),
            "p99": int(row.p99 or 0),
        },
    }


@router.get("/metrics/spend")
async def metrics_spend(
    session: SessionDep, _: AdminDep, days: Annotated[int, Query(ge=1, le=90)] = 14
) -> dict[str, Any]:
    since = _since(days)
    bucket = func.date_trunc("day", UsageRecord.created_at).label("day")
    rows = (
        await session.execute(
            select(
                bucket,
                func.sum(UsageRecord.cost_micros).label("spend"),
                func.count(UsageRecord.id).label("calls"),
            )
            .where(UsageRecord.created_at >= since)
            .group_by(bucket)
            .order_by(bucket)
        )
    ).all()
    return {
        "series": [
            {
                "day": r.day.date().isoformat(),
                "spend_micros": int(r.spend or 0),
                "spend_usd": round(int(r.spend or 0) / 1_000_000, 6),
                "calls": int(r.calls),
            }
            for r in rows
        ]
    }


@router.get("/metrics/latency")
async def metrics_latency(
    session: SessionDep, _: AdminDep, days: Annotated[int, Query(ge=1, le=90)] = 7
) -> dict[str, Any]:
    since = _since(days)
    bucket = func.date_trunc("hour", RequestTrace.created_at).label("hour")
    rows = (
        await session.execute(
            select(
                bucket,
                func.percentile_cont(0.5).within_group(RequestTrace.latency_ms).label("p50"),
                func.percentile_cont(0.95).within_group(RequestTrace.latency_ms).label("p95"),
                func.count(RequestTrace.id).label("requests"),
            )
            .where(RequestTrace.created_at >= since)
            .group_by(bucket)
            .order_by(bucket)
        )
    ).all()
    ttft = (
        await session.execute(
            select(
                func.percentile_cont(0.5).within_group(RequestTrace.ttft_ms).label("p50"),
                func.percentile_cont(0.95).within_group(RequestTrace.ttft_ms).label("p95"),
            ).where(RequestTrace.created_at >= since, RequestTrace.ttft_ms.isnot(None))
        )
    ).one()
    return {
        "series": [
            {
                "hour": r.hour.isoformat(),
                "p50_ms": int(r.p50 or 0),
                "p95_ms": int(r.p95 or 0),
                "requests": int(r.requests),
            }
            for r in rows
        ],
        "ttft_ms": {"p50": int(ttft.p50 or 0), "p95": int(ttft.p95 or 0)},
    }


@router.get("/metrics/cache")
async def metrics_cache(
    session: SessionDep, _: AdminDep, days: Annotated[int, Query(ge=1, le=90)] = 7
) -> dict[str, Any]:
    since = _since(days)
    rows = (
        await session.execute(
            select(RequestTrace.cache_status, func.count(RequestTrace.id).label("n"))
            .where(RequestTrace.created_at >= since)
            .group_by(RequestTrace.cache_status)
        )
    ).all()
    counts = {r.cache_status: int(r.n) for r in rows}
    total = sum(counts.values())
    hits = total - counts.get("miss", 0)
    return {
        "counts": counts,
        "total": total,
        "hit_rate": round(hits / total, 4) if total else 0.0,
    }


@router.get("/metrics/routes")
async def metrics_routes(
    session: SessionDep, _: AdminDep, days: Annotated[int, Query(ge=1, le=90)] = 7
) -> dict[str, Any]:
    since = _since(days)
    rows = (
        await session.execute(
            select(
                RequestTrace.provider,
                RequestTrace.model,
                func.count(RequestTrace.id).label("requests"),
                func.coalesce(func.sum(RequestTrace.cost_micros), 0).label("spend"),
                func.coalesce(func.sum(RequestTrace.fallback_count), 0).label("fallbacks"),
                func.percentile_cont(0.95)
                .within_group(RequestTrace.latency_ms)
                .label("p95"),
            )
            .where(RequestTrace.created_at >= since, RequestTrace.provider.isnot(None))
            .group_by(RequestTrace.provider, RequestTrace.model)
            .order_by(func.count(RequestTrace.id).desc())
        )
    ).all()
    health = (
        (
            await session.execute(
                select(ProviderHealthEvent)
                .where(ProviderHealthEvent.created_at >= since)
                .order_by(ProviderHealthEvent.created_at.desc())
                .limit(50)
            )
        )
        .scalars()
        .all()
    )
    return {
        "routes": [
            {
                "provider": r.provider,
                "model": r.model,
                "requests": int(r.requests),
                "spend_micros": int(r.spend or 0),
                "fallbacks": int(r.fallbacks or 0),
                "p95_ms": int(r.p95 or 0),
            }
            for r in rows
        ],
        "health_events": [
            {
                "provider": e.provider,
                "model": e.model,
                "state": e.state,
                "detail": e.detail,
                "at": e.created_at.isoformat(),
            }
            for e in health
        ],
    }


@router.get("/metrics/evals")
async def metrics_evals(
    session: SessionDep, _: AdminDep, limit: Annotated[int, Query(ge=1, le=200)] = 25
) -> dict[str, Any]:
    rows = (
        (
            await session.execute(
                select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit)
            )
        )
        .scalars()
        .all()
    )
    return {
        "runs": [
            {
                "id": str(r.id),
                "dataset": f"{r.dataset_name}@{r.dataset_version}",
                "candidate": r.candidate,
                "baseline": r.baseline,
                "passed": r.passed,
                "gate_failures": r.gate_failures,
                "metrics": r.metrics,
                "duration_ms": r.duration_ms,
                "at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }


@router.get("/traces")
async def list_traces(
    session: SessionDep, _: AdminDep, limit: Annotated[int, Query(ge=1, le=200)] = 50
) -> dict[str, Any]:
    rows = (
        (
            await session.execute(
                select(RequestTrace).order_by(RequestTrace.created_at.desc()).limit(limit)
            )
        )
        .scalars()
        .all()
    )
    return {
        "traces": [
            {
                "request_id": t.request_id,
                "model": t.model,
                "requested_model": t.requested_model,
                "provider": t.provider,
                "task": t.task_type,
                "cache": t.cache_status,
                "streamed": t.streamed,
                "prompt_tokens": t.prompt_tokens,
                "completion_tokens": t.completion_tokens,
                "cost_micros": t.cost_micros,
                "latency_ms": t.latency_ms,
                "ttft_ms": t.ttft_ms,
                "fallbacks": t.fallback_count,
                "attempts": t.attempt_count,
                "status": t.status_code,
                "error_kind": t.error_kind,
                "route_reason": t.route_reason,
                "prompt_redacted": t.prompt_redacted,
                "prompt_preview": t.prompt_preview,
                "at": t.created_at.isoformat(),
            }
            for t in rows
        ]
    }


@router.get("/budget/current")
async def current_period(_: AdminDep) -> dict[str, str]:
    return {"monthly": period_key("monthly"), "daily": period_key("daily")}
