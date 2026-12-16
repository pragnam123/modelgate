"""Wire compatibility: an OpenAI client must work by changing base_url alone."""

from __future__ import annotations

import json

import pytest

from tests.conftest import chat_body, read_sse

pytestmark = pytest.mark.integration

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


async def test_models_endpoint_matches_the_openai_shape(client) -> None:
    response = await client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert all(m["object"] == "model" and "id" in m for m in body["data"])
    assert "auto" in {m["id"] for m in body["data"]}


async def test_completion_response_shape(client, tenant) -> None:
    response = await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=chat_body("hello")
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert isinstance(body["created"], int)
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "stop"
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["prompt_tokens"] > 0


async def test_unknown_parameters_are_accepted_not_rejected(client, tenant) -> None:
    """A client sending newer OpenAI parameters must not get a 422."""
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body(
            "hello",
            logit_bias={"123": 1},
            some_future_openai_field={"nested": True},
            metadata={"trace": "abc"},
        ),
    )
    assert response.status_code == 200


async def test_system_and_developer_roles_are_both_honoured(client, tenant) -> None:
    for role in ("system", "developer"):
        response = await client.post(
            "/v1/chat/completions",
            headers=tenant.headers,
            json=chat_body(
                messages=[
                    {"role": role, "content": "be terse"},
                    {"role": "user", "content": f"hello from {role}"},
                ]
            ),
        )
        assert response.status_code == 200


async def test_multipart_content_is_flattened(client, tenant) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "part one"},
                        {"type": "text", "text": "part two"},
                    ],
                }
            ]
        ),
    )
    assert response.status_code == 200
    assert "part one" in response.json()["choices"][0]["message"]["content"]


async def test_tool_calls_round_trip(client, tenant) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body("weather in Berlin", tools=TOOLS, tool_choice="required"),
    )
    assert response.status_code == 200
    message = response.json()["choices"][0]["message"]
    assert message["content"] is None
    call = message["tool_calls"][0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"])["query"] == "weather in Berlin"
    assert response.json()["choices"][0]["finish_reason"] == "tool_calls"


async def test_tool_result_messages_are_accepted(client, tenant) -> None:
    """The second turn of a tool conversation must be routable."""
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body(
            messages=[
                {"role": "user", "content": "weather in Berlin"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city":"Berlin"}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "12C and cloudy"},
            ],
            tools=TOOLS,
        ),
    )
    assert response.status_code == 200


async def test_specific_tool_choice_is_respected(client, tenant) -> None:
    tools = [*TOOLS, {"type": "function", "function": {"name": "get_time", "parameters": {}}}]
    response = await client.post(
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body(
            "what time is it",
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "get_time"}},
        ),
    )
    calls = response.json()["choices"][0]["message"]["tool_calls"]
    assert calls[0]["function"]["name"] == "get_time"


# --------------------------------------------------------------------------
# streaming
# --------------------------------------------------------------------------
async def test_stream_emits_valid_sse_chunks(client, tenant) -> None:
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body("one two three four five", stream=True),
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        payloads = await read_sse(response)

    assert payloads[-1] == "[DONE]"
    chunks = [json.loads(p) for p in payloads[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert len({c["id"] for c in chunks}) == 1, "all chunks share one completion id"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    text = "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices")
    )
    assert text == "one two three four five"


async def test_stream_usage_is_reported_when_requested(client, tenant) -> None:
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body(
            "count the tokens", stream=True, stream_options={"include_usage": True}
        ),
    ) as response:
        payloads = await read_sse(response)

    chunks = [json.loads(p) for p in payloads if p != "[DONE]"]
    usage_chunks = [c for c in chunks if c.get("usage")]
    assert usage_chunks, "include_usage must produce a usage chunk"
    usage = usage_chunks[-1]["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


async def test_streamed_tool_call_deltas_reassemble(client, tenant) -> None:
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body("weather in Oslo", stream=True, tools=TOOLS, tool_choice="required"),
    ) as response:
        payloads = await read_sse(response)

    chunks = [json.loads(p) for p in payloads if p != "[DONE]"]
    name = ""
    arguments = ""
    for chunk in chunks:
        for choice in chunk.get("choices", []):
            for delta in choice["delta"].get("tool_calls", []) or []:
                function = delta.get("function") or {}
                name += function.get("name", "")
                arguments += function.get("arguments", "")
    assert name == "get_weather"
    assert json.loads(arguments)["query"] == "weather in Oslo"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


async def test_ttft_is_recorded_for_streams(client, tenant) -> None:
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=tenant.headers,
        json=chat_body("measure me", stream=True),
    ) as response:
        await read_sse(response)

    traces = await client.get(
        "/admin/traces?limit=1", headers={"X-Admin-Token": "test-admin-token"}
    )
    trace = traces.json()["traces"][0]
    assert trace["streamed"] is True
    assert trace["ttft_ms"] is not None


# --------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------
async def test_unknown_model_returns_a_readable_error(client, tenant) -> None:
    response = await client.post(
        "/v1/chat/completions", headers=tenant.headers, json=chat_body(model="gpt-42")
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "no_candidate"
    assert "gpt-42" in error["message"]


async def test_validation_errors_use_the_error_envelope(client, tenant) -> None:
    response = await client.post(
        "/v1/chat/completions", headers=tenant.headers, json={"model": "auto"}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_health_and_readiness(client) -> None:
    assert (await client.get("/healthz")).json() == {"status": "ok"}
    ready = await client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["checks"] == {"postgres": "ok", "redis": "ok"}


async def test_dashboard_is_served(client) -> None:
    response = await client.get("/dashboard")
    assert response.status_code == 200
    assert "ModelGate" in response.text
    # Self-hosted: the dashboard must not depend on an outbound CDN.
    assert "https://cdn" not in response.text
    assert "<script src=" not in response.text
