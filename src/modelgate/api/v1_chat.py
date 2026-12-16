"""OpenAI-compatible chat completions.

Order of operations, and why:

  authenticate -> rate limit -> route -> cache -> reserve budget -> execute

Routing happens *before* the cache lookup because cache entries are keyed on
the resolved model, not the requested one. A client asking for the virtual
model "auto" must not be served an answer produced by whichever model the
router happened to pick last week; keying on the resolved alias means a cache
hit is always an answer from the model that would be chosen now.

Budget reservation happens after the cache lookup because a cache hit costs
nothing upstream and must not consume budget.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import func, select

from modelgate.api.deps import IdentityDep, SessionDep, StateDep
from modelgate.api.security import Identity
from modelgate.api.state import GatewayState
from modelgate.budget.budget import BudgetExceeded, Reservation, period_key
from modelgate.budget.ratelimit import RateLimitExceeded
from modelgate.cache.semantic import eligibility
from modelgate.db.models import UsageRecord
from modelgate.db.session import session_scope
from modelgate.gateway.executor import AllProvidersFailed, ExecutionLog
from modelgate.providers.base import estimate_prompt_tokens
from modelgate.routing.router import NoCandidateError, RouteDecision
from modelgate.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChunkChoice,
    ChunkDelta,
    ModelCard,
    ModelList,
    Usage,
)
from modelgate.telemetry import otel
from modelgate.telemetry.redact import redact_prompt
from modelgate.telemetry.trace_store import TraceRecord, write_trace

logger = logging.getLogger(__name__)
router = APIRouter()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def _sse_done() -> str:
    return "data: [DONE]\n\n"


def _error(status: int, message: str, kind: str, code: str | None = None) -> HTTPException:
    return HTTPException(
        status_code=status,
        detail={"error": {"message": message, "type": kind, "code": code}},
    )


def serialize_response(response: ChatCompletionResponse) -> dict[str, Any]:
    """Dump a completion the way the OpenAI API does.

    `exclude_none` keeps the payload tidy, but OpenAI emits `"content": null`
    on a tool-call message and clients that parse strictly expect the key to be
    present, so it is restored here rather than dropped.
    """
    payload = response.model_dump(exclude_none=True)
    for choice, source in zip(payload.get("choices", []), response.choices, strict=False):
        message = choice.setdefault("message", {})
        if "content" not in message:
            message["content"] = source.message.content
    return payload


def chunks_from_response(
    response: ChatCompletionResponse, *, include_usage: bool
) -> list[ChatCompletionChunk]:
    """Replay a buffered response as a stream, so a cache hit can serve stream=true."""
    chunks: list[ChatCompletionChunk] = []
    base = {"id": response.id, "model": response.model}
    for choice in response.choices:
        chunks.append(
            ChatCompletionChunk(
                **base,
                choices=[
                    ChunkChoice(index=choice.index, delta=ChunkDelta(role="assistant"))
                ],
            )
        )
        if choice.message.content:
            chunks.append(
                ChatCompletionChunk(
                    **base,
                    choices=[
                        ChunkChoice(
                            index=choice.index,
                            delta=ChunkDelta(content=choice.message.content),
                        )
                    ],
                )
            )
        if choice.message.tool_calls:
            payload = ChatCompletionChunk(
                **base,
                choices=[ChunkChoice(index=choice.index, delta=ChunkDelta())],
            ).model_dump()
            payload["choices"][0]["delta"]["tool_calls"] = [
                {
                    "index": i,
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for i, call in enumerate(choice.message.tool_calls)
            ]
            chunks.append(ChatCompletionChunk.model_validate(payload))
        chunks.append(
            ChatCompletionChunk(
                **base,
                choices=[
                    ChunkChoice(
                        index=choice.index,
                        delta=ChunkDelta(),
                        finish_reason=choice.finish_reason or "stop",
                    )
                ],
            )
        )
    if include_usage:
        chunks.append(
            ChatCompletionChunk(**base, choices=[], usage=response.usage)
        )
    return chunks


def _response_headers(
    *,
    request_id: str,
    cache_status: str,
    decision: RouteDecision | None,
    log: ExecutionLog | None,
    cost_micros: int,
    latency_ms: int,
    expose_reason: bool,
) -> dict[str, str]:
    headers = {
        "X-ModelGate-Request-Id": request_id,
        "X-ModelGate-Cache": cache_status,
        "X-ModelGate-Cost-Micros": str(cost_micros),
        "X-ModelGate-Latency-Ms": str(latency_ms),
    }
    if log and log.model:
        headers["X-ModelGate-Provider"] = log.model.provider
        headers["X-ModelGate-Model"] = log.model.name
        headers["X-ModelGate-Fallbacks"] = str(log.fallback_count)
        headers["X-ModelGate-Attempts"] = str(log.attempt_count)
        if log.ttft_ms is not None:
            headers["X-ModelGate-TTFT-Ms"] = str(log.ttft_ms)
    elif decision:
        headers["X-ModelGate-Provider"] = decision.primary.provider
        headers["X-ModelGate-Model"] = decision.primary.name
    if decision:
        headers["X-ModelGate-Task"] = decision.task
        if expose_reason:
            # Header values must be latin-1 encodable and single-line.
            headers["X-ModelGate-Route-Reason"] = (
                decision.reason.replace("\n", " ").replace("µ", "u")[:900]
            )
    return headers


async def _safe_write_trace(record: TraceRecord, *, budget_period: str) -> None:
    """A telemetry failure must never fail a request that already succeeded."""
    try:
        async with session_scope() as session:
            await write_trace(session, record, budget_period=budget_period)
    except Exception:
        logger.exception("failed to persist trace for request %s", record.request_id)


async def _ensure_budget_seeded(
    state: GatewayState, session: SessionDep, identity: Identity
) -> None:
    """Rebuild the Redis spend counter from the ledger if it has gone missing."""
    if identity.budget_limit_micros is None:
        return
    pkey = period_key(identity.budget_period)  # type: ignore[arg-type]
    spent_key = state.budgets._spent_key(identity.tenant_id, pkey)
    if await state.redis.exists(spent_key):
        return
    total = (
        await session.execute(
            select(func.coalesce(func.sum(UsageRecord.cost_micros), 0)).where(
                UsageRecord.tenant_id == uuid.UUID(identity.tenant_id),
                UsageRecord.period_key == pkey,
            )
        )
    ).scalar_one()
    await state.budgets.seed_if_missing(
        identity.tenant_id, pkey, int(total), identity.budget_period  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------
@router.get("/models", response_model=ModelList)
async def list_models(state: StateDep) -> ModelList:
    return ModelList(
        data=[ModelCard(id=model_id) for model_id in state.registry.client_model_ids()]
    )


@router.post("/chat/completions")
async def create_chat_completion(
    body: ChatCompletionRequest,
    state: StateDep,
    session: SessionDep,
    identity: IdentityDep,
) -> Response:
    started = time.perf_counter()
    settings = state.settings
    request_id = f"req_{uuid.uuid4().hex[:24]}"
    redaction = redact_prompt(
        body, redact=settings.redact_prompts, preview_chars=settings.prompt_preview_chars
    )
    tracer = otel.get_tracer()

    def elapsed_ms() -> int:
        return int((time.perf_counter() - started) * 1000)

    def base_trace(**overrides: Any) -> TraceRecord:
        fields: dict[str, Any] = {
            "request_id": request_id,
            "tenant_id": identity.tenant_id,
            "requested_model": body.model,
            "streamed": body.stream,
            "prompt_redacted": redaction.redacted,
            "prompt_hash": redaction.prompt_hash,
            "prompt_preview": redaction.preview,
            "prompt_chars": redaction.prompt_chars,
            "latency_ms": elapsed_ms(),
        }
        fields.update(overrides)
        return TraceRecord(**fields)

    with tracer.start_as_current_span("modelgate.request") as span:
        span.set_attribute(otel.ATTR_REQUEST_ID, request_id)
        span.set_attribute(otel.ATTR_TENANT, identity.tenant_id)
        span.set_attribute(otel.ATTR_REQUESTED_MODEL, body.model)
        span.set_attribute(otel.ATTR_PROMPT_HASH, redaction.prompt_hash)
        span.set_attribute(otel.ATTR_PROMPT_CHARS, redaction.prompt_chars)
        if redaction.preview is not None:
            span.set_attribute(otel.ATTR_PROMPT_PREVIEW, redaction.preview)

        # -- rate limits ---------------------------------------------------
        estimated_prompt = estimate_prompt_tokens(body)
        token_cost = estimated_prompt + (
            body.effective_max_tokens or settings.budget_reserve_completion_tokens
        )
        try:
            await state.limiter.enforce(
                identity.api_key_id, "rpm", limit=identity.rate_limit_rpm, cost=1
            )
            await state.limiter.enforce(
                identity.api_key_id, "tpm", limit=identity.rate_limit_tpm, cost=token_cost
            )
        except RateLimitExceeded as exc:
            await _safe_write_trace(
                base_trace(status_code=429, error_kind="rate_limit", error_detail=str(exc)),
                budget_period=identity.budget_period,
            )
            return JSONResponse(
                status_code=429,
                headers={
                    "Retry-After": str(exc.result.retry_after_s),
                    "X-ModelGate-Request-Id": request_id,
                },
                content={
                    "error": {
                        "message": str(exc),
                        "type": "rate_limit_error",
                        "code": exc.result.dimension,
                    }
                },
            )

        # -- routing -------------------------------------------------------
        with tracer.start_as_current_span("modelgate.route"):
            circuit_states = await state.breaker.peek_many(
                [model.key for model in state.registry.enabled_models]
            )
            try:
                decision = state.router().route(body, circuit_states=circuit_states)
            except NoCandidateError as exc:
                await _safe_write_trace(
                    base_trace(
                        status_code=400,
                        error_kind="no_candidate",
                        error_detail=exc.message,
                        route_reason=exc.reason,
                    ),
                    budget_period=identity.budget_period,
                )
                raise _error(400, exc.message, "invalid_request_error", "no_candidate") from exc

        resolved_alias = decision.primary.alias
        span.set_attribute(otel.ATTR_TASK, decision.task)
        span.set_attribute(otel.ATTR_ROUTE_REASON, decision.reason)
        span.set_attribute(otel.ATTR_MODEL, resolved_alias)

        # -- cache ------------------------------------------------------------
        cache_opt = body.modelgate.cache if body.modelgate else None
        cache_status = "miss"
        cached: ChatCompletionResponse | None = None
        similarity: float | None = None

        with tracer.start_as_current_span("modelgate.cache_lookup") as cache_span:
            if settings.exact_cache_enabled and cache_opt is not False:
                hit = await state.exact_cache.get(
                    body, tenant_id=identity.tenant_id, model=resolved_alias
                )
                if hit is not None:
                    cached = hit.response
                    cache_status = "exact"

            semantic = eligibility(
                body,
                enabled=settings.semantic_cache_enabled,
                max_prompt_chars=settings.semantic_cache_max_prompt_chars,
            )
            if cached is None and cache_opt is not False and semantic.eligible:
                shit = await state.semantic_cache.lookup(
                    session, body, tenant_id=identity.tenant_id, model=resolved_alias
                )
                if shit is not None:
                    cached = shit.response
                    cache_status = "semantic"
                    similarity = shit.similarity
            cache_span.set_attribute(otel.ATTR_CACHE_STATUS, cache_status)
            if not semantic.eligible:
                cache_span.set_attribute("modelgate.semantic_skip_reason", semantic.reason)

        if cached is not None:
            cached.model = resolved_alias
            span.set_attribute(otel.ATTR_CACHE_STATUS, cache_status)
            span.set_attribute(otel.ATTR_COST_MICROS, 0)
            latency = elapsed_ms()
            await _safe_write_trace(
                base_trace(
                    provider="cache",
                    model=resolved_alias,
                    route_reason=decision.reason,
                    task_type=decision.task,
                    cache_status=cache_status,
                    prompt_tokens=cached.usage.prompt_tokens,
                    completion_tokens=cached.usage.completion_tokens,
                    cost_micros=0,
                    latency_ms=latency,
                    ttft_ms=latency,
                ),
                budget_period=identity.budget_period,
            )
            headers = _response_headers(
                request_id=request_id,
                cache_status=cache_status,
                decision=decision,
                log=None,
                cost_micros=0,
                latency_ms=latency,
                expose_reason=settings.expose_route_reason_header,
            )
            if similarity is not None:
                headers["X-ModelGate-Cache-Similarity"] = f"{similarity:.4f}"

            if body.stream:
                include_usage = bool(
                    body.stream_options and body.stream_options.include_usage
                )
                replay = chunks_from_response(cached, include_usage=include_usage)

                async def cached_stream() -> AsyncIterator[str]:
                    for chunk in replay:
                        yield _sse(chunk.model_dump(exclude_none=True))
                    yield _sse_done()

                return StreamingResponse(
                    cached_stream(), media_type="text/event-stream", headers=headers
                )
            return JSONResponse(content=serialize_response(cached), headers=headers)

        # -- budget reservation ------------------------------------------------
        await _ensure_budget_seeded(state, session, identity)
        estimate_micros = decision.est_cost_micros()
        try:
            reservation = await state.budgets.reserve(
                identity.tenant_id,
                estimate_micros,
                limit_micros=identity.budget_limit_micros,
                period=identity.budget_period,  # type: ignore[arg-type]
            )
        except BudgetExceeded as exc:
            await _safe_write_trace(
                base_trace(
                    status_code=402,
                    error_kind="budget_exceeded",
                    error_detail=str(exc),
                    route_reason=decision.reason,
                    task_type=decision.task,
                ),
                budget_period=identity.budget_period,
            )
            return JSONResponse(
                status_code=402,
                headers={"X-ModelGate-Request-Id": request_id},
                content={
                    "error": {
                        "message": str(exc),
                        "type": "budget_exceeded",
                        "code": "insufficient_budget",
                        "budget": {
                            "limit_micros": exc.status.limit_micros,
                            "spent_micros": exc.status.spent_micros,
                            "reserved_micros": exc.status.reserved_micros,
                            "requested_micros": exc.requested_micros,
                        },
                    }
                },
            )

        log = ExecutionLog()

        if body.stream:
            return StreamingResponse(
                _streaming_body(
                    body=body,
                    state=state,
                    identity=identity,
                    decision=decision,
                    reservation=reservation,
                    log=log,
                    request_id=request_id,
                    started=started,
                    redaction_hash=redaction.prompt_hash,
                    redaction_preview=redaction.preview,
                    redaction_chars=redaction.prompt_chars,
                    redacted=redaction.redacted,
                ),
                media_type="text/event-stream",
                headers=_response_headers(
                    request_id=request_id,
                    cache_status="miss",
                    decision=decision,
                    log=None,
                    cost_micros=0,
                    latency_ms=0,
                    expose_reason=settings.expose_route_reason_header,
                ),
            )

        # -- buffered execution -------------------------------------------------
        try:
            with tracer.start_as_current_span("modelgate.provider_call"):
                response = await state.executor.execute(body, decision.candidates, log)
        except AllProvidersFailed as exc:
            await state.budgets.release(reservation)
            await _safe_write_trace(
                base_trace(
                    provider=log.model.provider if log.model else None,
                    model=log.model.alias if log.model else None,
                    route_reason=decision.reason + " | " + "; ".join(log.notes),
                    task_type=decision.task,
                    fallback_count=log.fallback_count,
                    attempt_count=log.attempt_count,
                    status_code=exc.status_code,
                    error_kind=exc.kind,
                    error_detail=str(exc)[:2000],
                ),
                budget_period=identity.budget_period,
            )
            return JSONResponse(
                status_code=exc.status_code,
                headers={"X-ModelGate-Request-Id": request_id},
                content={
                    "error": {
                        "message": str(exc),
                        "type": "upstream_error",
                        "code": exc.kind,
                    }
                },
            )

        cost_micros = log.cost_micros
        await state.budgets.settle(reservation, cost_micros)

        # Exact cache may hold tool calls: the request is byte-identical, so the
        # same tool call with the same arguments is the correct answer. The
        # semantic cache may not, which is enforced inside SemanticCache.store.
        if settings.exact_cache_enabled and cache_opt is not False:
            await state.exact_cache.set(
                body, response, tenant_id=identity.tenant_id, model=resolved_alias
            )
        semantic = eligibility(
            body,
            enabled=settings.semantic_cache_enabled,
            max_prompt_chars=settings.semantic_cache_max_prompt_chars,
        )
        if semantic.eligible and cache_opt is not False:
            try:
                async with session_scope() as write_session:
                    await state.semantic_cache.store(
                        write_session,
                        body,
                        response,
                        tenant_id=identity.tenant_id,
                        model=resolved_alias,
                    )
            except Exception:
                logger.exception("semantic cache write failed for %s", request_id)

        latency = elapsed_ms()
        span.set_attribute(otel.ATTR_PROVIDER, log.model.provider if log.model else "")
        span.set_attribute(otel.ATTR_PROMPT_TOKENS, log.prompt_tokens)
        span.set_attribute(otel.ATTR_COMPLETION_TOKENS, log.completion_tokens)
        span.set_attribute(otel.ATTR_COST_MICROS, cost_micros)
        span.set_attribute(otel.ATTR_LATENCY_MS, latency)
        span.set_attribute(otel.ATTR_FALLBACKS, log.fallback_count)
        span.set_attribute(otel.ATTR_ATTEMPTS, log.attempt_count)

        await _safe_write_trace(
            base_trace(
                provider=log.model.provider if log.model else None,
                model=log.model.alias if log.model else None,
                route_reason=decision.reason
                + (" | " + "; ".join(log.notes) if log.notes else ""),
                task_type=decision.task,
                cache_status="miss",
                fallback_count=log.fallback_count,
                attempt_count=log.attempt_count,
                prompt_tokens=log.prompt_tokens,
                completion_tokens=log.completion_tokens,
                cost_micros=cost_micros,
                latency_ms=latency,
            ),
            budget_period=identity.budget_period,
        )
        return JSONResponse(
            content=serialize_response(response),
            headers=_response_headers(
                request_id=request_id,
                cache_status="miss",
                decision=decision,
                log=log,
                cost_micros=cost_micros,
                latency_ms=latency,
                expose_reason=settings.expose_route_reason_header,
            ),
        )


async def _streaming_body(
    *,
    body: ChatCompletionRequest,
    state: GatewayState,
    identity: Identity,
    decision: RouteDecision,
    reservation: Reservation | None,
    log: ExecutionLog,
    request_id: str,
    started: float,
    redaction_hash: str,
    redaction_preview: str | None,
    redaction_chars: int,
    redacted: bool,
) -> AsyncIterator[str]:
    """SSE generator. Owns settlement, cache writes and the trace for streams."""
    settings = state.settings
    status_code = 200
    error_kind: str | None = None
    error_detail: str | None = None
    assembled: list[str] = []
    tool_calls_seen = False
    final_id: str | None = None

    try:
        async for chunk in state.executor.execute_stream(body, decision.candidates, log):
            final_id = final_id or chunk.id
            for choice in chunk.choices:
                if choice.delta.content:
                    assembled.append(choice.delta.content)
                if choice.delta.tool_calls:
                    tool_calls_seen = True
            yield _sse(chunk.model_dump(exclude_none=True))

        if log.aborted_mid_stream:
            status_code = 502
            error_kind = getattr(log.error, "kind", "stream_interrupted")
            error_detail = str(log.error)[:2000] if log.error else None

        if body.stream_options and body.stream_options.include_usage and not log.aborted_mid_stream:
            usage_chunk = ChatCompletionChunk(
                id=final_id or f"chatcmpl-{uuid.uuid4().hex[:24]}",
                model=decision.primary.alias,
                choices=[],
                usage=Usage(
                    prompt_tokens=log.prompt_tokens,
                    completion_tokens=log.completion_tokens,
                    total_tokens=log.prompt_tokens + log.completion_tokens,
                ),
            )
            yield _sse(usage_chunk.model_dump(exclude_none=True))

        yield _sse_done()

    except AllProvidersFailed as exc:
        status_code = exc.status_code
        error_kind = exc.kind
        error_detail = str(exc)[:2000]
        yield _sse(
            {
                "error": {
                    "message": str(exc),
                    "type": "upstream_error",
                    "code": exc.kind,
                }
            }
        )
        yield _sse_done()
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("unhandled error in stream %s", request_id)
        status_code = 500
        error_kind = "internal_error"
        error_detail = str(exc)[:2000]
        yield _sse({"error": {"message": "internal error", "type": "internal_error"}})
        yield _sse_done()
    finally:
        cost_micros = log.cost_micros
        try:
            await state.budgets.settle(reservation, cost_micros)
        except Exception:
            logger.exception("budget settlement failed for %s", request_id)

        # A completed stream is cacheable; an aborted one is not - it would
        # persist a truncated answer as if it were whole.
        if (
            status_code == 200
            and settings.exact_cache_enabled
            and not log.aborted_mid_stream
            and (body.modelgate.cache if body.modelgate else None) is not False
        ):
            try:
                replay = ChatCompletionResponse(
                    model=decision.primary.alias,
                    choices=[
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "".join(assembled) or None,
                            },
                            "finish_reason": log.finish_reason or "stop",
                        }
                    ],
                    usage=Usage(
                        prompt_tokens=log.prompt_tokens,
                        completion_tokens=log.completion_tokens,
                        total_tokens=log.prompt_tokens + log.completion_tokens,
                    ),
                )
                if not tool_calls_seen:
                    await state.exact_cache.set(
                        body,
                        replay,
                        tenant_id=identity.tenant_id,
                        model=decision.primary.alias,
                    )
            except Exception:
                logger.exception("stream cache write failed for %s", request_id)

        latency = int((time.perf_counter() - started) * 1000)
        await _safe_write_trace(
            TraceRecord(
                request_id=request_id,
                tenant_id=identity.tenant_id,
                requested_model=body.model,
                provider=log.model.provider if log.model else None,
                model=log.model.alias if log.model else None,
                route_reason=decision.reason
                + (" | " + "; ".join(log.notes) if log.notes else ""),
                task_type=decision.task,
                streamed=True,
                cache_status="miss",
                fallback_count=log.fallback_count,
                attempt_count=log.attempt_count,
                prompt_tokens=log.prompt_tokens,
                completion_tokens=log.completion_tokens,
                cost_micros=cost_micros,
                latency_ms=latency,
                ttft_ms=log.ttft_ms,
                status_code=status_code,
                error_kind=error_kind,
                error_detail=error_detail,
                prompt_redacted=redacted,
                prompt_hash=redaction_hash,
                prompt_preview=redaction_preview,
                prompt_chars=redaction_chars,
            ),
            budget_period=identity.budget_period,
        )
