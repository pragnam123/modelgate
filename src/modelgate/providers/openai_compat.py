"""Generic provider for any OpenAI-compatible HTTP endpoint.

Covers OpenAI itself plus the many servers that speak the same wire format
(vLLM, Ollama, Together, Groq, OpenRouter, llama.cpp, ...). Only the base URL
and the API-key environment variable differ, so they live in YAML.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from modelgate.providers.base import (
    AuthError,
    BadRequest,
    ConnectionFailure,
    ModelNotAvailable,
    Provider,
    ProviderConfig,
    ProviderError,
    ProviderModel,
    ProviderTimeout,
    RateLimitError,
    ServerError,
    StreamInterrupted,
    StreamResult,
    estimate_prompt_tokens,
    estimate_tokens,
)
from modelgate.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _raise_for_status(response: httpx.Response, provider: str, body: str) -> None:
    code = response.status_code
    snippet = body[:400]
    if code == 429:
        raise RateLimitError(f"{provider}: 429 {snippet}", retry_after_s=_retry_after(response))
    if code in (401, 403):
        raise AuthError(f"{provider}: {code} {snippet}")
    if code == 404:
        raise ModelNotAvailable(f"{provider}: 404 {snippet}")
    if 400 <= code < 500:
        raise BadRequest(f"{provider}: {code} {snippet}")
    if code >= 500:
        raise ServerError(f"{provider}: {code} {snippet}")


class OpenAICompatProvider(Provider):
    def __init__(
        self, config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        """`transport` is a test seam: it lets the suite drive this provider
        against a simulated upstream without a network or an API key."""
        super().__init__(config)
        if not config.base_url:
            raise ValueError(f"provider {config.name}: base_url is required")
        self.base_url = config.base_url.rstrip("/")
        self.api_key_env = config.api_key_env
        self.timeout = httpx.Timeout(
            config.timeout_s or 60.0, connect=config.options.get("connect_timeout_s", 5.0)
        )
        self.extra_headers: dict[str, str] = dict(config.options.get("headers") or {})
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"content-type": "application/json", **self.extra_headers}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise AuthError(
                    f"{self.name}: environment variable {self.api_key_env} is not set"
                )
            headers["authorization"] = f"Bearer {key}"
        return headers

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
                http2=False,
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def chat(
        self, request: ChatCompletionRequest, model: ProviderModel
    ) -> ChatCompletionResponse:
        payload = request.provider_payload(model.name)
        payload["stream"] = False
        client = self._get_client()
        try:
            response = await client.post(
                "/chat/completions", json=payload, headers=self._headers()
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{self.name}: timeout: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ConnectionFailure(f"{self.name}: transport error: {exc}") from exc

        text = response.text
        if response.status_code >= 400:
            _raise_for_status(response, self.name, text)
        try:
            data: dict[str, Any] = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ServerError(f"{self.name}: non-JSON response: {text[:200]}") from exc

        data.setdefault("model", model.alias)
        parsed = ChatCompletionResponse.model_validate(data)
        if parsed.usage.total_tokens == 0 and parsed.usage.prompt_tokens == 0:
            # Some compatible servers omit usage; fall back to an estimate so
            # cost accounting still produces a number (flagged as estimated).
            prompt_tokens = estimate_prompt_tokens(request)
            completion = sum(
                estimate_tokens(choice.message.content or "") for choice in parsed.choices
            )
            parsed.usage.prompt_tokens = prompt_tokens
            parsed.usage.completion_tokens = completion
            parsed.usage.total_tokens = prompt_tokens + completion
        return parsed

    async def stream(
        self, request: ChatCompletionRequest, model: ProviderModel, result: StreamResult
    ) -> AsyncIterator[ChatCompletionChunk]:
        payload = request.provider_payload(model.name)
        payload["stream"] = True
        payload.setdefault("stream_options", {"include_usage": True})
        client = self._get_client()
        completion_text_len = 0
        saw_any_chunk = False

        try:
            async with client.stream(
                "POST", "/chat/completions", json=payload, headers=self._headers()
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")
                    _raise_for_status(response, self.name, body)
                async for line in response.aiter_lines():
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if usage := obj.get("usage"):
                        result.raw_usage = usage
                        result.prompt_tokens = usage.get("prompt_tokens", result.prompt_tokens)
                        result.completion_tokens = usage.get(
                            "completion_tokens", result.completion_tokens
                        )
                    if not obj.get("choices"):
                        continue
                    obj.setdefault("model", model.alias)
                    chunk = ChatCompletionChunk.model_validate(obj)
                    saw_any_chunk = True
                    for choice in chunk.choices:
                        if choice.delta.content:
                            completion_text_len += len(choice.delta.content)
                        if choice.finish_reason:
                            result.finish_reason = choice.finish_reason
                    yield chunk
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            if saw_any_chunk:
                raise StreamInterrupted(f"{self.name}: stream timed out mid-flight") from exc
            raise ProviderTimeout(f"{self.name}: timeout before first chunk") from exc
        except httpx.HTTPError as exc:
            if saw_any_chunk:
                raise StreamInterrupted(f"{self.name}: stream broke: {exc}") from exc
            raise ConnectionFailure(f"{self.name}: transport error: {exc}") from exc

        if not result.prompt_tokens:
            result.prompt_tokens = estimate_prompt_tokens(request)
        if not result.completion_tokens:
            result.completion_tokens = estimate_tokens("x" * completion_text_len)
