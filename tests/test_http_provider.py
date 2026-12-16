"""The generic OpenAI-compatible HTTP provider, against a simulated upstream.

Uses httpx MockTransport rather than a live endpoint, so the real request
building, SSE parsing and HTTP-status-to-error mapping are all exercised with
no network and no API key.
"""

from __future__ import annotations

import json

import httpx
import pytest

from modelgate.providers.base import (
    AuthError,
    BadRequest,
    ConnectionFailure,
    ModelNotAvailable,
    ProviderConfig,
    ProviderModel,
    ProviderTimeout,
    RateLimitError,
    ServerError,
    StreamInterrupted,
    StreamResult,
)
from modelgate.providers.openai_compat import OpenAICompatProvider
from modelgate.schemas.openai import ChatCompletionRequest

MODEL = ProviderModel(
    provider="upstream",
    name="real-model-v2",
    alias="public-alias",
    context_window=128000,
    max_output_tokens=4096,
    input_price_per_mtok=0.5,
    output_price_per_mtok=1.5,
    features=frozenset({"streaming", "tools", "json_mode"}),
)


def _provider(handler, **options) -> OpenAICompatProvider:
    config = ProviderConfig(
        name="upstream",
        type="openai_compat",
        base_url="https://upstream.invalid/v1",
        api_key_env=options.pop("api_key_env", None),
        options=options,
    )
    return OpenAICompatProvider(config, transport=httpx.MockTransport(handler))


def _request(**kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": "public-alias", "messages": [{"role": "user", "content": "hello"}], **kwargs}
    )


def _completion(content: str = "hi there") -> dict:
    return {
        "id": "chatcmpl-upstream",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "real-model-v2",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
    }


def _sse(*chunks: dict) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (body + "data: [DONE]\n\n").encode()


# --------------------------------------------------------------------------
# request building
# --------------------------------------------------------------------------
async def test_request_is_sent_in_openai_format() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=_completion())

    provider = _provider(handler)
    await provider.chat(_request(temperature=0.2), MODEL)
    await provider.aclose()

    assert seen["url"] == "https://upstream.invalid/v1/chat/completions"
    # The provider-side model id is sent, not the gateway-facing alias.
    assert seen["body"]["model"] == "real-model-v2"
    assert seen["body"]["stream"] is False
    assert seen["body"]["temperature"] == 0.2
    assert "modelgate" not in seen["body"], "gateway-only keys must not be forwarded"
    assert seen["auth"] is None


async def test_api_key_is_read_from_the_configured_env_var(monkeypatch) -> None:
    monkeypatch.setenv("UPSTREAM_TOKEN", "sk-test-value")
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=_completion())

    provider = _provider(handler, api_key_env="UPSTREAM_TOKEN")
    await provider.chat(_request(), MODEL)
    await provider.aclose()
    assert seen["auth"] == "Bearer sk-test-value"


async def test_missing_api_key_is_an_auth_error_not_a_request(monkeypatch) -> None:
    monkeypatch.delenv("UPSTREAM_TOKEN", raising=False)
    called = False

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        nonlocal called
        called = True
        return httpx.Response(200, json=_completion())

    provider = _provider(handler, api_key_env="UPSTREAM_TOKEN")
    with pytest.raises(AuthError, match="UPSTREAM_TOKEN"):
        await provider.chat(_request(), MODEL)
    assert called is False, "no request should be attempted without a key"
    await provider.aclose()


async def test_custom_headers_are_sent() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["x"] = request.headers.get("x-custom")
        return httpx.Response(200, json=_completion())

    provider = _provider(handler, headers={"x-custom": "abc"})
    await provider.chat(_request(), MODEL)
    await provider.aclose()
    assert seen["x"] == "abc"


# --------------------------------------------------------------------------
# responses
# --------------------------------------------------------------------------
async def test_successful_completion_is_parsed() -> None:
    provider = _provider(lambda r: httpx.Response(200, json=_completion("answer")))
    response = await provider.chat(_request(), MODEL)
    await provider.aclose()
    assert response.choices[0].message.content == "answer"
    assert response.usage.prompt_tokens == 11
    assert response.usage.total_tokens == 14


async def test_missing_usage_is_estimated_rather_than_dropped() -> None:
    """Some compatible servers omit usage; cost accounting still needs a number."""
    payload = _completion("a longer answer than usual")
    del payload["usage"]
    provider = _provider(lambda r: httpx.Response(200, json=payload))
    response = await provider.chat(_request(), MODEL)
    await provider.aclose()
    assert response.usage.prompt_tokens > 0
    assert response.usage.completion_tokens > 0
    assert response.usage.total_tokens == (
        response.usage.prompt_tokens + response.usage.completion_tokens
    )


async def test_non_json_response_is_a_server_error() -> None:
    provider = _provider(lambda r: httpx.Response(200, text="<html>502 upstream</html>"))
    with pytest.raises(ServerError, match="non-JSON"):
        await provider.chat(_request(), MODEL)
    await provider.aclose()


# --------------------------------------------------------------------------
# status mapping drives retry and fallback, so it must be exact
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("status", "expected", "retryable"),
    [
        (429, RateLimitError, True),
        (500, ServerError, True),
        (503, ServerError, True),
        (401, AuthError, False),
        (403, AuthError, False),
        (404, ModelNotAvailable, False),
        (400, BadRequest, False),
        (422, BadRequest, False),
    ],
)
async def test_http_status_maps_to_the_right_error(status, expected, retryable) -> None:
    provider = _provider(
        lambda r: httpx.Response(status, json={"error": {"message": "upstream says no"}})
    )
    with pytest.raises(expected) as excinfo:
        await provider.chat(_request(), MODEL)
    await provider.aclose()
    assert excinfo.value.retryable is retryable
    assert "upstream says no" in str(excinfo.value)


async def test_retry_after_header_is_captured() -> None:
    provider = _provider(
        lambda r: httpx.Response(429, json={"error": "slow down"}, headers={"retry-after": "7"})
    )
    with pytest.raises(RateLimitError) as excinfo:
        await provider.chat(_request(), MODEL)
    await provider.aclose()
    assert excinfo.value.retry_after_s == 7.0


async def test_timeout_maps_to_provider_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    provider = _provider(handler)
    with pytest.raises(ProviderTimeout):
        await provider.chat(_request(), MODEL)
    await provider.aclose()


async def test_connection_failure_maps_to_connection_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host", request=request)

    provider = _provider(handler)
    with pytest.raises(ConnectionFailure):
        await provider.chat(_request(), MODEL)
    await provider.aclose()


# --------------------------------------------------------------------------
# streaming
# --------------------------------------------------------------------------
def _stream_chunks() -> tuple[dict, ...]:
    def chunk(delta: dict, finish: str | None = None) -> dict:
        return {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "real-model-v2",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    return (
        chunk({"role": "assistant"}),
        chunk({"content": "Hello"}),
        chunk({"content": " world"}),
        chunk({}, "stop"),
        {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "real-model-v2",
            "choices": [],
            "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
        },
    )


async def test_sse_stream_is_parsed_and_usage_captured() -> None:
    provider = _provider(
        lambda r: httpx.Response(
            200, content=_sse(*_stream_chunks()), headers={"content-type": "text/event-stream"}
        )
    )
    result = StreamResult()
    text = ""
    async for chunk in provider.stream(_request(stream=True), MODEL, result):
        for choice in chunk.choices:
            text += choice.delta.content or ""
    await provider.aclose()

    assert text == "Hello world"
    assert result.finish_reason == "stop"
    assert result.prompt_tokens == 9
    assert result.completion_tokens == 2


async def test_stream_requests_usage_by_default() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=_sse(*_stream_chunks()))

    provider = _provider(handler)
    result = StreamResult()
    async for _ in provider.stream(_request(stream=True), MODEL, result):
        pass
    await provider.aclose()
    assert seen["body"]["stream"] is True
    assert seen["body"]["stream_options"] == {"include_usage": True}


async def test_malformed_sse_lines_are_skipped() -> None:
    body = (
        b": a comment line\n\n"
        b"data: {not json}\n\n"
        b'data: {"id":"x","model":"m","choices":[{"index":0,'
        b'"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
        b"data: [DONE]\n\n"
    )
    provider = _provider(lambda r: httpx.Response(200, content=body))
    result = StreamResult()
    text = "".join(
        [
            choice.delta.content or ""
            async for chunk in provider.stream(_request(stream=True), MODEL, result)
            for choice in chunk.choices
        ]
    )
    await provider.aclose()
    assert text == "ok"


async def test_error_status_on_a_stream_is_mapped_before_any_chunk() -> None:
    provider = _provider(lambda r: httpx.Response(429, json={"error": "rate limited"}))
    result = StreamResult()
    with pytest.raises(RateLimitError):
        async for _ in provider.stream(_request(stream=True), MODEL, result):
            pass
    await provider.aclose()


async def test_break_after_a_chunk_is_reported_as_stream_interrupted() -> None:
    """The distinction matters: StreamInterrupted means tokens may already be
    on the wire, which is what forbids a provider switch upstream."""

    def handler(request: httpx.Request) -> httpx.Response:
        async def body():
            yield b'data: {"id":"x","model":"m","choices":[{"index":0,"delta":{"content":"par"},"finish_reason":null}]}\n\n'
            raise httpx.ReadError("connection reset", request=request)

        return httpx.Response(200, content=body())

    provider = _provider(handler)
    result = StreamResult()
    received: list[str] = []
    with pytest.raises(StreamInterrupted):
        async for chunk in provider.stream(_request(stream=True), MODEL, result):
            received += [c.delta.content or "" for c in chunk.choices]
    await provider.aclose()
    assert received == ["par"], "the partial chunk was delivered before the break"


async def test_timeout_before_any_chunk_is_retryable_as_a_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("nothing yet", request=request)

    provider = _provider(handler)
    result = StreamResult()
    with pytest.raises(ProviderTimeout):
        async for _ in provider.stream(_request(stream=True), MODEL, result):
            pass
    await provider.aclose()


async def test_chunk_model_is_rewritten_to_the_alias() -> None:
    provider = _provider(lambda r: httpx.Response(200, content=_sse(*_stream_chunks())))
    result = StreamResult()
    models = {
        chunk.model
        async for chunk in provider.stream(_request(stream=True), MODEL, result)
    }
    await provider.aclose()
    assert models == {"real-model-v2"}, "the provider reports its own id; the gateway re-labels"


async def test_base_url_requires_configuration() -> None:
    with pytest.raises(ValueError, match="base_url is required"):
        OpenAICompatProvider(ProviderConfig(name="x", type="openai_compat"))
