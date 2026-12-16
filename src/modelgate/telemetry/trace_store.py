"""Durable request traces and the spend ledger."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from modelgate.budget.budget import period_key
from modelgate.db.models import RequestTrace, UsageRecord


@dataclass(slots=True)
class TraceRecord:
    request_id: str
    tenant_id: str | None
    requested_model: str
    provider: str | None = None
    model: str | None = None
    route_reason: str = ""
    task_type: str | None = None
    streamed: bool = False
    cache_status: str = "miss"
    fallback_count: int = 0
    attempt_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_micros: int = 0
    latency_ms: int = 0
    ttft_ms: int | None = None
    status_code: int = 200
    error_kind: str | None = None
    error_detail: str | None = None
    prompt_redacted: bool = True
    prompt_hash: str = ""
    prompt_preview: str | None = None
    prompt_chars: int = 0


async def write_trace(
    session: AsyncSession, record: TraceRecord, *, budget_period: str = "monthly"
) -> None:
    """Persist the trace and, when money was spent, the usage row.

    Trace writing never raises into the request path: a telemetry failure must
    not turn a successful completion into an error for the client. The caller
    wraps this accordingly.
    """
    session.add(
        RequestTrace(
            request_id=record.request_id,
            tenant_id=uuid.UUID(record.tenant_id) if record.tenant_id else None,
            requested_model=record.requested_model,
            provider=record.provider,
            model=record.model,
            route_reason=record.route_reason,
            task_type=record.task_type,
            streamed=record.streamed,
            cache_status=record.cache_status,
            fallback_count=record.fallback_count,
            attempt_count=record.attempt_count,
            prompt_tokens=record.prompt_tokens,
            completion_tokens=record.completion_tokens,
            cost_micros=record.cost_micros,
            latency_ms=record.latency_ms,
            ttft_ms=record.ttft_ms,
            status_code=record.status_code,
            error_kind=record.error_kind,
            error_detail=record.error_detail,
            prompt_redacted=record.prompt_redacted,
            prompt_hash=record.prompt_hash,
            prompt_preview=record.prompt_preview,
            prompt_chars=record.prompt_chars,
        )
    )
    if record.tenant_id and record.cost_micros > 0:
        session.add(
            UsageRecord(
                tenant_id=uuid.UUID(record.tenant_id),
                request_id=record.request_id,
                period_key=period_key(budget_period),  # type: ignore[arg-type]
                provider=record.provider or "unknown",
                model=record.model or "unknown",
                prompt_tokens=record.prompt_tokens,
                completion_tokens=record.completion_tokens,
                cost_micros=record.cost_micros,
            )
        )
