"""Provider abstraction and the error taxonomy that drives retry/fallback."""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from modelgate.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)


class ProviderError(Exception):
    """Base class. `retryable` decides whether backoff is worth attempting."""

    retryable: bool = False
    status_code: int = 502
    kind: str = "provider_error"

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after_s = retry_after_s


class RateLimitError(ProviderError):
    retryable = True
    status_code = 429
    kind = "rate_limit"


class ServerError(ProviderError):
    retryable = True
    status_code = 502
    kind = "server_error"


class ProviderTimeout(ProviderError):
    retryable = True
    status_code = 504
    kind = "timeout"


class ConnectionFailure(ProviderError):
    retryable = True
    status_code = 502
    kind = "connection"


class StreamInterrupted(ProviderError):
    """Upstream stream ended or broke part-way through."""

    retryable = True
    status_code = 502
    kind = "stream_interrupted"


class BadRequest(ProviderError):
    retryable = False
    status_code = 400
    kind = "bad_request"


class AuthError(ProviderError):
    retryable = False
    status_code = 401
    kind = "auth"


class ModelNotAvailable(ProviderError):
    retryable = False
    status_code = 404
    kind = "model_not_available"


@dataclass(slots=True)
class ProviderModel:
    """A single model exposed by a provider, with the facts the router needs."""

    provider: str
    name: str                      # provider-side model id
    alias: str                     # gateway-side id clients ask for
    context_window: int
    max_output_tokens: int
    input_price_per_mtok: float    # USD per 1M input tokens
    output_price_per_mtok: float
    features: frozenset[str] = frozenset()
    quality: float = 0.5           # 0..1, operator-assigned
    typical_latency_ms: int = 500  # operator-assigned prior, used for routing
    tasks: frozenset[str] = frozenset()
    enabled: bool = True

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.name}"

    def supports(self, feature: str) -> bool:
        return feature in self.features

    def cost_micros(self, prompt_tokens: int, completion_tokens: int) -> int:
        """USD per 1M tokens x tokens == micro-USD exactly, so this stays integral."""
        return round(
                prompt_tokens * self.input_price_per_mtok
                + completion_tokens * self.output_price_per_mtok
            )


@dataclass(slots=True)
class StreamResult:
    """Accumulated totals a streaming call reports once it finishes."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    raw_usage: dict[str, Any] | None = None


@dataclass(slots=True)
class ProviderConfig:
    name: str
    type: str
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_s: float | None = None
    options: dict[str, Any] = field(default_factory=dict)


class Provider(abc.ABC):
    """Every provider implements both a buffered and a streaming call."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self.name = config.name

    @abc.abstractmethod
    async def chat(
        self, request: ChatCompletionRequest, model: ProviderModel
    ) -> ChatCompletionResponse:
        ...

    @abc.abstractmethod
    def stream(
        self, request: ChatCompletionRequest, model: ProviderModel, result: StreamResult
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Yield OpenAI-shaped chunks and fill `result` with final totals."""

    async def aclose(self) -> None:
        return None


def estimate_tokens(text: str) -> int:
    """Cheap, model-agnostic estimate.

    The gateway prefers provider-reported usage for billing; this is only used
    for routing decisions and up-front budget reservation, where being roughly
    right and fast beats being exact and slow. ~4 characters per token.
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_prompt_tokens(request: ChatCompletionRequest) -> int:
    total = 0
    for message in request.messages:
        total += estimate_tokens(message.text()) + 4  # per-message overhead
        if message.tool_calls:
            for call in message.tool_calls:
                total += estimate_tokens(call.function.name + call.function.arguments)
    if request.tools:
        for tool in request.tools:
            total += estimate_tokens(
                tool.function.name
                + (tool.function.description or "")
                + str(tool.function.parameters or "")
            )
    return total + 3
