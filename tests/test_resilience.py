"""Failure injection: retries, circuit breaking, fallback, and the one rule
that bounds all of them - no provider switch once the client has started
receiving a stream.

Faults come from FakeProvider rather than mocks, so the code under test is the
real retry loop, the real breaker and the real streaming generator.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from modelgate.gateway.executor import AllProvidersFailed, ExecutionLog, Executor
from modelgate.providers.base import BadRequest, RateLimitError, ServerError
from modelgate.resilience.circuit import CircuitBreaker, CircuitConfig
from modelgate.resilience.retry import RetryPolicy, retry_async
from modelgate.schemas.openai import ChatCompletionRequest
from tests.conftest import chat_body, fake_model, read_sse

pytestmark = pytest.mark.integration


def _provider(name: str, model_name: str, **fault: Any) -> dict[str, Any]:
    return {
        "name": name,
        "type": "fake",
        "options": {
            "behavior": {"mode": "echo", "chunk_words": 1},
            "fault": {"ttft_ms": 1, "chunk_delay_ms": 0, "latency_ms": 1, **fault},
        },
        "models": [fake_model(model_name, alias="shared", quality=0.5)],
    }


@pytest.fixture
def providers_config() -> dict[str, Any]:
    """Two providers serving one alias: primary is faulty, backup is healthy.

    Identical prices and latencies so routing order is decided only by the
    tie-break (provider/model key), making fallback order deterministic:
    `backup/...` sorts before `primary/...`, so primary is given the lower
    quality to keep it first.
    """
    primary = _provider("primary", "flaky")
    primary["models"][0]["quality"] = 0.9       # chosen first
    backup = _provider("backup", "healthy")
    backup["models"][0]["quality"] = 0.5
    return {"providers": [primary, backup], "virtual_models": {"auto": {}}}


@pytest.fixture
def settings_overrides() -> dict[str, Any]:
    return {"circuit_failure_threshold": 3, "circuit_open_s": 2, "retry_max_attempts": 3}


def _fault(**kwargs: Any) -> dict[str, Any]:
    return {"modelgate": {"fault": kwargs}}


# --------------------------------------------------------------------------
# retry policy
# --------------------------------------------------------------------------
async def test_retry_succeeds_after_transient_rate_limit() -> None:
    calls: list[int] = []

    async def operation(attempt: int) -> str:
        calls.append(attempt)
        if attempt < 3:
            raise RateLimitError("429", retry_after_s=0.0)
        return "ok"

    policy = RetryPolicy(max_attempts=5, base_delay_s=0.0, max_delay_s=0.0)
    value, attempts = await retry_async(operation, policy)
    assert value == "ok"
    assert attempts == 3
    assert calls == [1, 2, 3]


async def test_retry_does_not_retry_non_retryable_errors() -> None:
    calls: list[int] = []

    async def operation(attempt: int) -> str:
        calls.append(attempt)
        raise BadRequest("malformed")

    policy = RetryPolicy(max_attempts=5, base_delay_s=0.0)
    with pytest.raises(BadRequest):
        await retry_async(operation, policy)
    assert calls == [1], "a 400 must not be retried"


async def test_retry_gives_up_after_max_attempts() -> None:
    attempts: list[int] = []

    async def operation(attempt: int) -> str:
        attempts.append(attempt)
        raise ServerError("500")

    policy = RetryPolicy(max_attempts=3, base_delay_s=0.0, max_delay_s=0.0)
    with pytest.raises(ServerError):
        await retry_async(operation, policy)
    assert attempts == [1, 2, 3]


async def test_jitter_stays_within_the_capped_window() -> None:
    policy = RetryPolicy(base_delay_s=0.5, max_delay_s=4.0)
    for attempt in range(1, 6):
        cap = min(4.0, 0.5 * 2 ** (attempt - 1))
        for _ in range(200):
            assert 0.0 <= policy.delay_for(attempt) <= cap


async def test_retry_after_header_is_respected_over_jitter() -> None:
    policy = RetryPolicy(base_delay_s=0.001, max_delay_s=0.002)
    assert policy.delay_for(1, retry_after_s=2.5) >= 2.5


# --------------------------------------------------------------------------
# fallback (buffered)
# --------------------------------------------------------------------------
async def test_buffered_request_falls_back_to_healthy_provider(client, tenant) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body(
            "fall back please",
            model="shared",
            **_fault(providers={"primary": {"always_fail": True, "fail_status": 503}}),
        ),
    )
    # The faulty provider is tried (and retried) first, then the backup serves it.
    assert response.status_code == 200
    assert response.headers["X-ModelGate-Provider"] == "backup"
    assert int(response.headers["X-ModelGate-Fallbacks"]) == 1
    assert response.json()["choices"][0]["message"]["content"] == "fall back please"


async def test_all_providers_failing_returns_an_upstream_error(
    client, tenant, app
) -> None:
    # The per-request fault applies to every fake provider, so nothing is healthy.
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body("no hope", model="shared", **_fault(always_fail=True, fail_status=500)),
    )
    assert response.status_code in (502, 503)
    body = response.json()
    assert body["error"]["type"] == "upstream_error"
    assert "primary" in body["error"]["message"]
    assert "backup" in body["error"]["message"]


async def test_transient_failure_is_retried_on_the_same_provider(
    client, tenant, app
) -> None:
    """fail_first_n=1 fails once, so the retry should win without falling back."""
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body(
            "retry me",
            model="shared",
            **_fault(providers={"primary": {"fail_first_n": 1, "fail_status": 429}}),
        ),
    )
    assert response.status_code == 200
    assert response.headers["X-ModelGate-Provider"] == "primary"
    assert int(response.headers["X-ModelGate-Fallbacks"]) == 0
    assert int(response.headers["X-ModelGate-Attempts"]) >= 2


# --------------------------------------------------------------------------
# circuit breaker
# --------------------------------------------------------------------------
async def test_circuit_opens_and_router_stops_offering_the_provider(
    client, tenant, app, redis
) -> None:
    state = app.state.gateway
    breaker = state.breaker
    key = "primary/flaky"

    for _ in range(state.settings.circuit_failure_threshold):
        await breaker.record_failure(key)

    assert await breaker.peek(key) == "open"

    decision = state.router().route(
        ChatCompletionRequest.model_validate(chat_body("hi", model="shared")),
        circuit_states=await breaker.peek_many(["primary/flaky", "backup/healthy"]),
    )
    assert decision.primary.key == "backup/healthy"
    assert any("circuit open" in why for _, why in decision.excluded)
    assert "circuit open" in decision.reason

    response = await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=chat_body("hi", model="shared")
    )
    assert response.status_code == 200
    assert response.headers["X-ModelGate-Provider"] == "backup"


async def test_half_open_admits_exactly_one_probe(redis) -> None:
    breaker = CircuitBreaker(
        redis, CircuitConfig(failure_threshold=1, window_s=60, open_s=0, half_open_max_calls=1)
    )
    key = "p/m"
    await breaker.record_failure(key)
    assert await breaker.peek(key) == "half_open"  # open_s=0 -> immediately probing

    first = await breaker.acquire(key)
    second = await breaker.acquire(key)
    assert first.allowed is True
    assert second.allowed is False, "a second concurrent probe must be refused"

    await breaker.record_success(key)
    assert await breaker.peek(key) == "closed"


async def test_failure_during_half_open_reopens_the_circuit(redis) -> None:
    breaker = CircuitBreaker(
        redis, CircuitConfig(failure_threshold=1, window_s=60, open_s=0, half_open_max_calls=1)
    )
    key = "p/m"
    await breaker.record_failure(key)
    assert (await breaker.acquire(key)).allowed is True
    state, _ = await breaker.record_failure(key)
    assert state == "open"


# --------------------------------------------------------------------------
# the streaming invariant
# --------------------------------------------------------------------------
async def test_stream_failure_before_first_chunk_falls_back_cleanly(
    client, tenant, app
) -> None:
    """No bytes sent yet, so switching providers is safe and invisible."""
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body(
            "one two three",
            model="shared",
            stream=True,
            **_fault(providers={"primary": {"always_fail": True, "fail_status": 503}}),
        ),
    ) as response:
        assert response.status_code == 200
        payloads = await read_sse(response)

    assert payloads[-1] == "[DONE]"
    chunks = [json.loads(p) for p in payloads[:-1]]
    text = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if c.get("choices")
    )
    assert text == "one two three", "the client must receive one complete answer"
    assert all("modelgate_error" not in c for c in chunks)
    # Every chunk came from the same (backup) model.
    assert {c["model"] for c in chunks} == {"shared"}


async def test_no_provider_switch_after_the_first_chunk(client, tenant, app) -> None:
    """THE INVARIANT.

    The stream breaks part-way through. A fallback here would splice a second
    model's output onto a half-finished sentence under a different completion
    id, so the gateway must stop instead: the client gets what was produced
    plus an explicit error terminator, and the backup is never called.
    """
    backup = app.state.gateway.registry.provider("backup")
    backup.call_log.clear()

    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body(
            "alpha beta gamma delta epsilon",
            model="shared",
            stream=True,
            **_fault(providers={"primary": {"break_stream_after": 3}}),
        ),
    ) as response:
        assert response.status_code == 200  # headers were already sent
        payloads = await read_sse(response)

    chunks = [json.loads(p) for p in payloads if p != "[DONE]"]
    errors = [c for c in chunks if "modelgate_error" in c]

    assert len(errors) == 1, "an interrupted stream must be terminated explicitly"
    assert errors[0]["choices"][0]["finish_reason"] == "error"
    assert errors[0]["modelgate_error"]["recoverable"] is False
    assert "fallback not permitted" in errors[0]["modelgate_error"]["detail"]

    # Partial content was delivered, and it is a prefix of the real answer.
    text = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if c.get("choices") and "modelgate_error" not in c
    )
    assert text
    assert "alpha beta gamma delta epsilon".startswith(text)
    assert text != "alpha beta gamma delta epsilon", "the stream should be truncated"

    assert backup.call_log == [], (
        "the backup provider must never be invoked after the first chunk is sent"
    )


async def test_executor_records_the_abort_without_falling_back(
    registry, redis, settings
) -> None:
    """Same invariant at the executor level, where the log is directly visible."""
    breaker = CircuitBreaker(redis, CircuitConfig(failure_threshold=99))
    executor = Executor(registry, breaker, RetryPolicy(max_attempts=3, base_delay_s=0.0))
    request = ChatCompletionRequest.model_validate(
        chat_body("alpha beta gamma delta", model="shared", stream=True,
                  **_fault(providers={"primary": {"break_stream_after": 2}}))
    )
    candidates = registry.models_for_alias("shared")
    assert len(candidates) == 2

    log = ExecutionLog()
    received = [chunk async for chunk in executor.execute_stream(request, candidates, log)]

    assert log.aborted_mid_stream is True
    assert log.fallback_count == 0, "no fallback is permitted once a chunk is out"
    assert log.attempt_count == 1, "nor is a retry on the same provider"
    assert received[-1].choices[0].finish_reason == "error"
    assert any("fallback" in note and "forbidden" in note for note in log.notes)


async def test_aborted_stream_is_not_cached(client, tenant, app) -> None:
    """A truncated answer must not be replayed later as if it were complete."""
    body = chat_body(
        "alpha beta gamma delta epsilon",
        model="shared",
        stream=True,
        **_fault(providers={"primary": {"break_stream_after": 3}}),
    )
    async with client.stream(
        "POST", "/v1/chat/completions", headers=tenant.headers, json=body
    ) as response:
        await read_sse(response)

    # Same request again, this time with no injected fault: it must reach a
    # provider rather than being served the truncated earlier answer.
    clean = chat_body("alpha beta gamma delta epsilon", model="shared", stream=True)
    async with client.stream(
        "POST", "/v1/chat/completions", headers=tenant.headers, json=clean
    ) as response:
        assert response.headers["X-ModelGate-Cache"] == "miss"
        payloads = await read_sse(response)
    chunks = [json.loads(p) for p in payloads if p != "[DONE]"]
    text = "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices")
    )
    assert text == "alpha beta gamma delta epsilon"


async def test_all_streaming_providers_failing_emits_an_error_event(
    client, tenant
) -> None:
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body("doomed", model="shared", stream=True,
                       **_fault(always_fail=True, fail_status=500)),
    ) as response:
        payloads = await read_sse(response)

    assert payloads[-1] == "[DONE]"
    error = json.loads(payloads[0])
    assert error["error"]["type"] == "upstream_error"


async def test_executor_raises_when_every_candidate_fails(registry, redis) -> None:
    breaker = CircuitBreaker(redis, CircuitConfig(failure_threshold=99))
    executor = Executor(registry, breaker, RetryPolicy(max_attempts=2, base_delay_s=0.0))
    request = ChatCompletionRequest.model_validate(
        chat_body("x", model="shared", **_fault(always_fail=True, fail_status=500))
    )
    log = ExecutionLog()
    with pytest.raises(AllProvidersFailed) as excinfo:
        await executor.execute(request, registry.models_for_alias("shared"), log)
    assert len(excinfo.value.attempts) == 2
    assert log.fallback_count == 1
