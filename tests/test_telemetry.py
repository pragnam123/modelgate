"""Traces, cost accounting and prompt redaction."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from modelgate.cache.keys import sha256_hex
from modelgate.db.models import RequestTrace, UsageRecord
from modelgate.schemas.openai import ChatCompletionRequest
from modelgate.telemetry.redact import redact_prompt
from tests.conftest import chat_body

pytestmark = pytest.mark.integration

SECRET = "my social security number is 123-45-6789"


# --------------------------------------------------------------------------
# redaction unit tests
# --------------------------------------------------------------------------
def test_redaction_keeps_only_a_hash_and_a_length() -> None:
    request = ChatCompletionRequest.model_validate(chat_body(SECRET))
    result = redact_prompt(request, redact=True, preview_chars=200)
    assert result.redacted is True
    assert result.preview is None
    assert result.prompt_chars > 0
    assert result.prompt_hash == sha256_hex(request.all_text())
    assert SECRET not in result.prompt_hash


def test_disabling_redaction_yields_a_bounded_preview() -> None:
    request = ChatCompletionRequest.model_validate(chat_body("x" * 1000))
    result = redact_prompt(request, redact=False, preview_chars=50)
    assert result.redacted is False
    assert result.preview is not None
    assert "more chars" in result.preview
    assert len(result.preview) < 120, "the preview must stay bounded"


def test_hash_is_stable_and_discriminating() -> None:
    first = ChatCompletionRequest.model_validate(chat_body("same"))
    second = ChatCompletionRequest.model_validate(chat_body("same"))
    third = ChatCompletionRequest.model_validate(chat_body("different"))
    a = redact_prompt(first, redact=True, preview_chars=10).prompt_hash
    b = redact_prompt(second, redact=True, preview_chars=10).prompt_hash
    c = redact_prompt(third, redact=True, preview_chars=10).prompt_hash
    assert a == b
    assert a != c


# --------------------------------------------------------------------------
# traces
# --------------------------------------------------------------------------
async def test_prompts_are_redacted_in_traces_by_default(
    client, tenant, session
) -> None:
    await client.post("/v1/chat/completions", headers=tenant.headers, json=chat_body(SECRET))

    trace = (
        await session.execute(select(RequestTrace).order_by(RequestTrace.created_at.desc()))
    ).scalars().first()
    assert trace is not None
    assert trace.prompt_redacted is True
    assert trace.prompt_preview is None
    assert trace.prompt_hash
    assert SECRET not in (trace.route_reason or "")
    assert "123-45-6789" not in str(
        {c.name: getattr(trace, c.name) for c in trace.__table__.columns}
    ), "no column may contain the prompt text"


async def test_trace_records_the_full_decision(client, tenant, session) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body("trace me", modelgate={"task": "classify"}),
    )
    request_id = response.headers["X-ModelGate-Request-Id"]

    trace = (
        await session.execute(
            select(RequestTrace).where(RequestTrace.request_id == request_id)
        )
    ).scalar_one()

    assert trace.task_type == "classify"
    assert trace.provider and trace.model
    assert trace.cache_status == "miss"
    assert trace.prompt_tokens > 0
    assert trace.completion_tokens > 0
    assert trace.cost_micros > 0
    assert trace.latency_ms >= 0
    assert trace.status_code == 200
    assert trace.attempt_count >= 1
    assert "task=classify" in trace.route_reason
    assert "chose" in trace.route_reason


async def test_cache_hits_are_traced_at_zero_cost(client, tenant, session) -> None:
    body = chat_body("cache me")
    await client.post("/v1/chat/completions", headers=tenant.headers, json=body)
    hit = await client.post("/v1/chat/completions", headers=tenant.headers, json=body)
    assert hit.headers["X-ModelGate-Cache"] == "exact"

    traces = (
        (
            await session.execute(
                select(RequestTrace).order_by(RequestTrace.created_at.asc())
            )
        )
        .scalars()
        .all()
    )
    assert [t.cache_status for t in traces] == ["miss", "exact"]
    assert traces[1].cost_micros == 0
    assert traces[1].provider == "cache"


async def test_usage_ledger_matches_the_charged_cost(client, tenant, session) -> None:
    response = await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=chat_body("bill me")
    )
    charged = int(response.headers["X-ModelGate-Cost-Micros"])

    record = (await session.execute(select(UsageRecord))).scalars().one()
    assert record.cost_micros == charged
    assert record.prompt_tokens > 0
    assert record.period_key


async def test_cache_hits_write_no_usage_row(client, tenant, session) -> None:
    body = chat_body("free second time")
    await client.post("/v1/chat/completions", headers=tenant.headers, json=body)
    await client.post("/v1/chat/completions", headers=tenant.headers, json=body)
    rows = (await session.execute(select(UsageRecord))).scalars().all()
    assert len(rows) == 1, "a cache hit costs nothing, so it is not in the ledger"


async def test_failed_requests_are_traced_with_their_error(
    client, tenant, session
) -> None:
    response = await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=chat_body(model="nope")
    )
    assert response.status_code == 400
    trace = (
        await session.execute(select(RequestTrace).order_by(RequestTrace.created_at.desc()))
    ).scalars().first()
    assert trace is not None
    assert trace.status_code == 400
    assert trace.error_kind == "no_candidate"


# --------------------------------------------------------------------------
# opt-in preview
# --------------------------------------------------------------------------
class TestWithRedactionDisabled:
    @pytest.fixture
    def settings_overrides(self) -> dict[str, Any]:
        return {"redact_prompts": False, "prompt_preview_chars": 24}

    async def test_preview_is_stored_and_truncated(self, client, tenant, session) -> None:
        await client.post(
            "/v1/chat/completions",
            headers=tenant.headers,
            json=chat_body("a very long prompt that should be cut off well before the end"),
        )
        trace = (
            await session.execute(
                select(RequestTrace).order_by(RequestTrace.created_at.desc())
            )
        ).scalars().first()
        assert trace is not None
        assert trace.prompt_redacted is False
        assert trace.prompt_preview is not None
        assert "more chars" in trace.prompt_preview
        assert len(trace.prompt_preview) < 80


# --------------------------------------------------------------------------
# metrics aggregation
# --------------------------------------------------------------------------
async def test_metrics_summary_aggregates_traffic(client, tenant, admin_headers) -> None:
    for i in range(4):
        await client.post(
            "/v1/chat/completions", headers=tenant.headers, json=chat_body(f"metric {i}")
        )
    await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=chat_body("metric 0")
    )  # a cache hit

    summary = (
        await client.get("/admin/metrics/summary?days=1", headers=admin_headers)
    ).json()
    assert summary["requests"] == 5
    assert summary["cache_hits"] == 1
    assert summary["cache_hit_rate"] == pytest.approx(0.2)
    assert summary["spend_micros"] > 0
    assert summary["latency_ms"]["p95"] >= summary["latency_ms"]["p50"]
    assert summary["errors"] == 0


async def test_metrics_endpoints_return_their_shapes(
    client, tenant, admin_headers
) -> None:
    await client.post("/v1/chat/completions", headers=tenant.headers, json=chat_body("x"))

    spend = (await client.get("/admin/metrics/spend?days=7", headers=admin_headers)).json()
    assert spend["series"] and "spend_usd" in spend["series"][0]

    latency = (
        await client.get("/admin/metrics/latency?days=7", headers=admin_headers)
    ).json()
    assert "ttft_ms" in latency and latency["series"]

    cache = (await client.get("/admin/metrics/cache?days=7", headers=admin_headers)).json()
    assert cache["total"] >= 1 and "hit_rate" in cache

    routes = (await client.get("/admin/metrics/routes?days=7", headers=admin_headers)).json()
    assert routes["routes"] and routes["routes"][0]["requests"] >= 1

    evals = (await client.get("/admin/metrics/evals", headers=admin_headers)).json()
    assert evals["runs"] == []
