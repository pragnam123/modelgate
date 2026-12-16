"""Cache correctness: both caches must be isolated, and the semantic cache must
never touch tool calls.

A cache leak across tenants is the worst bug a gateway can have - one
customer's answer served to another - so isolation is asserted on every
dimension of the key: tenant, model, system prompt, and request parameters.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import func, select

from modelgate.cache.keys import exact_cache_key, semantic_scope, system_hash
from modelgate.cache.semantic import eligibility
from modelgate.db.models import SemanticCacheEntry
from modelgate.schemas.openai import ChatCompletionRequest
from tests.conftest import chat_body, fake_model

pytestmark = pytest.mark.integration

QUESTION = "What is the capital of France?"


@pytest.fixture
def providers_config() -> dict[str, Any]:
    """Two distinct aliases, so model isolation can be tested."""
    return {
        "providers": [
            {
                "name": "p1",
                "type": "fake",
                "options": {
                    "behavior": {"mode": "echo"},
                    "fault": {"ttft_ms": 1, "chunk_delay_ms": 0, "latency_ms": 1},
                },
                "models": [
                    fake_model("alpha", quality=0.6),
                    fake_model("beta", quality=0.6, input_price=0.2, output_price=0.6),
                ],
            }
        ],
        "virtual_models": {"auto": {}},
    }


@pytest.fixture
def settings_overrides() -> dict[str, Any]:
    return {
        "semantic_cache_enabled": True,
        "semantic_similarity_threshold": 0.95,
        "exact_cache_enabled": True,
    }


def _body(content: str = QUESTION, system: str | None = None, **extra: Any) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})
    return chat_body(model=extra.pop("model", "alpha"), messages=messages, **extra)


# --------------------------------------------------------------------------
# key construction
# --------------------------------------------------------------------------
def test_exact_key_separates_every_dimension() -> None:
    base = ChatCompletionRequest.model_validate(_body(system="be terse"))
    key = exact_cache_key(base, tenant_id="t1", model="alpha")

    assert exact_cache_key(base, tenant_id="t2", model="alpha") != key, "tenant"
    assert exact_cache_key(base, tenant_id="t1", model="beta") != key, "model"

    other_system = ChatCompletionRequest.model_validate(_body(system="be verbose"))
    assert exact_cache_key(other_system, tenant_id="t1", model="alpha") != key, "system"

    hotter = ChatCompletionRequest.model_validate(_body(system="be terse", temperature=0.9))
    assert exact_cache_key(hotter, tenant_id="t1", model="alpha") != key, "parameters"

    with_tools = ChatCompletionRequest.model_validate(
        _body(system="be terse", tools=[{"type": "function", "function": {"name": "f"}}])
    )
    assert exact_cache_key(with_tools, tenant_id="t1", model="alpha") != key, "tools"

    # Identical input must still collide, or the cache never hits at all.
    repeat = ChatCompletionRequest.model_validate(_body(system="be terse"))
    assert exact_cache_key(repeat, tenant_id="t1", model="alpha") == key


def test_semantic_scope_pins_tenant_model_and_system() -> None:
    request = ChatCompletionRequest.model_validate(_body(system="be terse"))
    scope = semantic_scope(request, tenant_id="t1", model="alpha")
    assert scope == {
        "tenant_id": "t1",
        "model": "alpha",
        "system_hash": system_hash(request),
    }


# --------------------------------------------------------------------------
# exact cache over HTTP
# --------------------------------------------------------------------------
async def test_exact_cache_hits_on_repeat(client, tenant) -> None:
    first = await client.post("/v1/chat/completions", headers=tenant.headers, json=_body())
    assert first.status_code == 200
    assert first.headers["X-ModelGate-Cache"] == "miss"
    assert int(first.headers["X-ModelGate-Cost-Micros"]) > 0

    second = await client.post("/v1/chat/completions", headers=tenant.headers, json=_body())
    assert second.headers["X-ModelGate-Cache"] == "exact"
    assert int(second.headers["X-ModelGate-Cost-Micros"]) == 0, "a cache hit costs nothing"
    assert (
        second.json()["choices"][0]["message"]["content"]
        == first.json()["choices"][0]["message"]["content"]
    )
    # A replay is still its own completion from the client's point of view.
    assert second.json()["id"] != first.json()["id"]


async def test_exact_cache_is_isolated_by_tenant(client, tenant, other_tenant) -> None:
    primed = await client.post("/v1/chat/completions", headers=tenant.headers, json=_body())
    assert primed.headers["X-ModelGate-Cache"] == "miss"

    leaked = await client.post(
        "/v1/chat/completions", headers=other_tenant.headers, json=_body()
    )
    assert leaked.headers["X-ModelGate-Cache"] == "miss", (
        "another tenant's identical request must not hit the first tenant's entry"
    )

    # And the second tenant now has its own entry.
    again = await client.post(
        "/v1/chat/completions", headers=other_tenant.headers, json=_body()
    )
    assert again.headers["X-ModelGate-Cache"] == "exact"


async def test_exact_cache_is_isolated_by_system_prompt(client, tenant) -> None:
    await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=_body(system="be terse")
    )
    other = await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=_body(system="be verbose")
    )
    assert other.headers["X-ModelGate-Cache"] == "miss"


async def test_exact_cache_is_isolated_by_model(client, tenant) -> None:
    await client.post("/v1/chat/completions", headers=tenant.headers, json=_body(model="alpha"))
    other = await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=_body(model="beta")
    )
    assert other.headers["X-ModelGate-Cache"] == "miss"


async def test_cache_can_be_bypassed_per_request(client, tenant) -> None:
    await client.post("/v1/chat/completions", headers=tenant.headers, json=_body())
    bypassed = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=_body(modelgate={"cache": False}),
    )
    assert bypassed.headers["X-ModelGate-Cache"] == "miss"
    assert int(bypassed.headers["X-ModelGate-Cost-Micros"]) > 0


async def test_streaming_request_can_be_served_from_cache(client, tenant) -> None:
    """A buffered answer is replayed as a stream rather than re-billed."""
    await client.post("/v1/chat/completions", headers=tenant.headers, json=_body())

    async with client.stream(
        "POST", "/v1/chat/completions", headers=tenant.headers, json=_body(stream=True)
    ) as response:
        assert response.headers["X-ModelGate-Cache"] == "exact"
        assert int(response.headers["X-ModelGate-Cost-Micros"]) == 0
        payloads = [line[6:] async for line in response.aiter_lines() if line.startswith("data: ")]
    assert payloads[-1] == "[DONE]"


# --------------------------------------------------------------------------
# semantic cache
# --------------------------------------------------------------------------
async def test_semantic_cache_hits_an_equivalent_prompt(client, tenant) -> None:
    """Punctuation and casing differ, so the exact key misses but the vector matches."""
    first = await client.post("/v1/chat/completions", headers=tenant.headers, json=_body(QUESTION))
    assert first.headers["X-ModelGate-Cache"] == "miss"

    variant = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=_body("what is the CAPITAL of france"),
    )
    assert variant.headers["X-ModelGate-Cache"] == "semantic"
    assert float(variant.headers["X-ModelGate-Cache-Similarity"]) >= 0.95
    assert int(variant.headers["X-ModelGate-Cost-Micros"]) == 0


async def test_semantic_cache_misses_an_unrelated_prompt(client, tenant) -> None:
    await client.post("/v1/chat/completions", headers=tenant.headers, json=_body(QUESTION))
    unrelated = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=_body("How do I bake sourdough bread?"),
    )
    assert unrelated.headers["X-ModelGate-Cache"] == "miss"


async def test_semantic_cache_is_isolated_by_tenant(
    client, tenant, other_tenant, session
) -> None:
    await client.post("/v1/chat/completions", headers=tenant.headers, json=_body(QUESTION))

    leaked = await client.post(
        "/v1/chat/completions",
        headers=other_tenant.headers,
        json=_body("what is the CAPITAL of france"),
    )
    assert leaked.headers["X-ModelGate-Cache"] == "miss", (
        "the vector search must be scoped to the asking tenant"
    )

    rows = (
        await session.execute(
            select(SemanticCacheEntry.tenant_id, func.count())
            .group_by(SemanticCacheEntry.tenant_id)
        )
    ).all()
    assert len(rows) == 2, "each tenant stores its own entry"


async def test_semantic_cache_is_isolated_by_system_prompt(client, tenant) -> None:
    await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=_body(QUESTION, system="answer in English"),
    )
    other = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=_body("what is the CAPITAL of france", system="answer in French"),
    )
    assert other.headers["X-ModelGate-Cache"] == "miss", (
        "a different system prompt is a different question"
    )


async def test_semantic_cache_is_isolated_by_model(client, tenant) -> None:
    await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=_body(QUESTION, model="alpha")
    )
    other = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=_body("what is the CAPITAL of france", model="beta"),
    )
    assert other.headers["X-ModelGate-Cache"] == "miss"


# --------------------------------------------------------------------------
# tool calls must never be semantically cached
# --------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up the weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def test_tool_requests_are_ineligible_for_the_semantic_cache() -> None:
    request = ChatCompletionRequest.model_validate(_body(QUESTION, tools=TOOLS))
    decision = eligibility(request, enabled=True, max_prompt_chars=8000)
    assert decision.eligible is False
    assert "tools" in decision.reason


def test_multi_sample_requests_are_ineligible() -> None:
    request = ChatCompletionRequest.model_validate(_body(QUESTION, n=3))
    decision = eligibility(request, enabled=True, max_prompt_chars=8000)
    assert decision.eligible is False


def test_oversized_prompts_are_ineligible() -> None:
    request = ChatCompletionRequest.model_validate(_body("x" * 9000))
    decision = eligibility(request, enabled=True, max_prompt_chars=8000)
    assert decision.eligible is False
    assert "longer than" in decision.reason


async def test_tool_call_response_is_never_written_to_the_semantic_cache(
    client, tenant, session
) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=_body("weather in Paris", tools=TOOLS, tool_choice="required"),
    )
    assert response.status_code == 200
    calls = response.json()["choices"][0]["message"]["tool_calls"]
    assert calls and calls[0]["function"]["name"] == "get_weather"

    count = (
        await session.execute(select(func.count()).select_from(SemanticCacheEntry))
    ).scalar_one()
    assert count == 0, "a tool call must leave no semantic-cache entry behind"


async def test_tool_requests_do_not_read_the_semantic_cache(client, tenant) -> None:
    """Prime a plain-text answer, then ask the same thing with tools enabled.

    The semantically similar text answer must not be returned in place of
    letting the model decide to call a tool.
    """
    await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=_body("weather in Paris")
    )
    with_tools = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=_body("weather in Paris", tools=TOOLS, tool_choice="required"),
    )
    assert with_tools.headers["X-ModelGate-Cache"] == "miss"
    assert with_tools.json()["choices"][0]["message"]["tool_calls"]


async def test_exact_cache_does_serve_repeated_tool_calls(client, tenant) -> None:
    """Exact matches are different: byte-identical input, so the same call is right."""
    body = _body("weather in Paris", tools=TOOLS, tool_choice="required")
    first = await client.post("/v1/chat/completions", headers=tenant.headers, json=body)
    second = await client.post("/v1/chat/completions", headers=tenant.headers, json=body)
    assert first.headers["X-ModelGate-Cache"] == "miss"
    assert second.headers["X-ModelGate-Cache"] == "exact"
    assert (
        second.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        == first.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    )
