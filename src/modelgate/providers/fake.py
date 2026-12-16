"""A deterministic in-process provider that can be told to misbehave.

Exists so the whole gateway - routing, retries, circuit breaking, fallback,
budgets, caching and the eval gate - can be exercised in CI with no API key
and no network. Fault injection is what makes the resilience tests real
rather than mocked.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from modelgate.providers.base import (
    BadRequest,
    Provider,
    ProviderConfig,
    ProviderModel,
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
    Choice,
    ChoiceMessage,
    ChunkChoice,
    ChunkDelta,
    FunctionCall,
    ToolCall,
    ToolCallDelta,
    Usage,
)


@dataclass
class FaultSpec:
    """How the fake provider should fail. All knobs default to 'behave'."""

    ttft_ms: int = 10
    chunk_delay_ms: int = 2
    latency_ms: int = 20
    fail_first_n: int = 0           # fail the first N calls, then succeed
    fail_status: int = 500          # 429 or 5xx
    fail_rate: float = 0.0          # probability per call
    break_stream_after: int | None = None  # emit N chunks, then break
    retry_after_s: float | None = None
    seed: int | None = None
    always_fail: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> FaultSpec:
        if not data:
            return cls()
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    def merged(self, override: dict[str, Any] | None, provider: str | None = None) -> FaultSpec:
        """Apply an override, optionally scoped to one provider.

        A flat override applies to every fake provider, which is what you want
        for "make everything fail". To break one provider and leave another
        healthy - the shape of every fallback test - nest the fault under
        `providers: {<name>: {...}}`.
        """
        if not override:
            return self
        data = {f: getattr(self, f) for f in self.__dataclass_fields__}
        known = set(data)
        flat = {k: v for k, v in override.items() if k in known}
        scoped: dict[str, Any] = {}
        targeted = override.get("providers")
        if isinstance(targeted, dict):
            if provider is None or provider not in targeted:
                # A scoped override names other providers; this one is healthy.
                return FaultSpec(**data) if not flat else FaultSpec(**{**data, **flat})
            scoped = {
                k: v for k, v in (targeted.get(provider) or {}).items() if k in known
            }
        data.update(flat)
        data.update(scoped)
        return FaultSpec(**data)


@dataclass
class Behavior:
    """How the fake provider shapes its (deterministic) answer."""

    mode: str = "echo"              # echo | canned | json | tool
    prefix: str = ""
    canned: str = "ok"
    uppercase: bool = False
    max_words: int | None = None
    chunk_words: int = 3
    tool_name: str | None = None
    responses: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Behavior:
        if not data:
            return cls()
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


class FakeProvider(Provider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.fault = FaultSpec.from_dict(config.options.get("fault"))
        self.behavior = Behavior.from_dict(config.options.get("behavior"))
        self._calls = 0
        self.call_log: list[dict[str, Any]] = []

    # -- helpers ---------------------------------------------------------
    def _last_user_text(self, request: ChatCompletionRequest) -> str:
        for message in reversed(request.messages):
            if message.role == "user":
                return message.text()
        return ""

    def _answer_text(self, request: ChatCompletionRequest) -> str:
        query = self._last_user_text(request)
        lowered = query.lower()
        for rule in self.behavior.responses:
            if rule.get("match", "").lower() in lowered:
                return rule.get("content", "")
        if self.behavior.mode == "canned":
            text = self.behavior.canned
        elif self.behavior.mode == "json":
            text = json.dumps({"echo": query, "model": self.name}, separators=(",", ":"))
        else:
            text = f"{self.behavior.prefix}{query}" if self.behavior.prefix else query
            if not text:
                text = "ok"
        if self.behavior.max_words is not None:
            text = " ".join(text.split()[: self.behavior.max_words])
        if self.behavior.uppercase:
            text = text.upper()
        return text

    def _should_emit_tool_call(self, request: ChatCompletionRequest) -> bool:
        if not request.tools:
            return False
        if self.behavior.mode == "tool":
            return True
        choice = request.tool_choice
        if choice == "required":
            return True
        return bool(isinstance(choice, dict) and choice.get("type") == "function")

    def _tool_call(self, request: ChatCompletionRequest) -> ToolCall:
        assert request.tools
        wanted = self.behavior.tool_name
        chosen = request.tools[0]
        if isinstance(request.tool_choice, dict):
            wanted = (request.tool_choice.get("function") or {}).get("name") or wanted
        if wanted:
            for tool in request.tools:
                if tool.function.name == wanted:
                    chosen = tool
                    break
        args = {"query": self._last_user_text(request)}
        digest = hashlib.sha256(
            f"{chosen.function.name}:{args['query']}".encode()
        ).hexdigest()[:16]
        return ToolCall(
            id=f"call_{digest}",
            function=FunctionCall(
                name=chosen.function.name,
                arguments=json.dumps(args, separators=(",", ":")),
            ),
        )

    def _effective_fault(self, request: ChatCompletionRequest) -> FaultSpec:
        override = request.modelgate.fault if request.modelgate else None
        return self.fault.merged(override, provider=self.name)

    def _maybe_fail(self, fault: FaultSpec, call_index: int) -> None:
        trip = fault.always_fail or call_index <= fault.fail_first_n
        if not trip and fault.fail_rate > 0:
            rng = random.Random(fault.seed if fault.seed is not None else None)
            trip = rng.random() < fault.fail_rate
        if not trip:
            return
        if fault.fail_status == 429:
            raise RateLimitError(
                f"{self.name}: injected rate limit", retry_after_s=fault.retry_after_s
            )
        if fault.fail_status == 400:
            raise BadRequest(f"{self.name}: injected bad request")
        raise ServerError(f"{self.name}: injected {fault.fail_status}")

    @staticmethod
    async def _sleep_ms(ms: float) -> None:
        if ms > 0:
            await asyncio.sleep(ms / 1000.0)

    # -- Provider API ------------------------------------------------------
    async def chat(
        self, request: ChatCompletionRequest, model: ProviderModel
    ) -> ChatCompletionResponse:
        self._calls += 1
        call_index = self._calls
        fault = self._effective_fault(request)
        self.call_log.append({"mode": "chat", "model": model.name, "at": time.time()})

        await self._sleep_ms(fault.latency_ms)
        self._maybe_fail(fault, call_index)

        prompt_tokens = estimate_prompt_tokens(request)
        if prompt_tokens > model.context_window:
            raise BadRequest(
                f"{self.name}: {prompt_tokens} prompt tokens exceeds context window "
                f"{model.context_window}"
            )

        if self._should_emit_tool_call(request):
            call = self._tool_call(request)
            message = ChoiceMessage(content=None, tool_calls=[call])
            completion_tokens = estimate_tokens(call.function.name + call.function.arguments)
            finish = "tool_calls"
        else:
            text = self._answer_text(request)
            if request.effective_max_tokens:
                budget = request.effective_max_tokens * 4
                text = text[:budget]
            message = ChoiceMessage(content=text)
            completion_tokens = estimate_tokens(text)
            finish = "stop"

        return ChatCompletionResponse(
            model=model.alias,
            choices=[Choice(index=0, message=message, finish_reason=finish)],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            system_fingerprint=f"fake-{model.name}",
        )

    async def stream(
        self, request: ChatCompletionRequest, model: ProviderModel, result: StreamResult
    ) -> AsyncIterator[ChatCompletionChunk]:
        self._calls += 1
        call_index = self._calls
        fault = self._effective_fault(request)
        self.call_log.append({"mode": "stream", "model": model.name, "at": time.time()})

        # Failures before first byte are safely retryable/fallback-able.
        self._maybe_fail(fault, call_index)
        await self._sleep_ms(fault.ttft_ms)

        stream_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        prompt_tokens = estimate_prompt_tokens(request)
        result.prompt_tokens = prompt_tokens

        def envelope(choice: ChunkChoice) -> ChatCompletionChunk:
            return ChatCompletionChunk(id=stream_id, model=model.alias, choices=[choice])

        yield envelope(ChunkChoice(index=0, delta=ChunkDelta(role="assistant")))
        emitted = 1

        if self._should_emit_tool_call(request):
            call = self._tool_call(request)
            yield envelope(
                ChunkChoice(
                    index=0,
                    delta=ChunkDelta(
                        tool_calls=[
                            ToolCallDelta(
                                index=0,
                                id=call.id,
                                type="function",
                                function={"name": call.function.name, "arguments": ""},
                            )
                        ]
                    ),
                )
            )
            emitted += 1
            for piece in _chunks(call.function.arguments, 12):
                if fault.break_stream_after is not None and emitted >= fault.break_stream_after:
                    raise StreamInterrupted(f"{self.name}: injected stream break")
                await self._sleep_ms(fault.chunk_delay_ms)
                yield envelope(
                    ChunkChoice(
                        index=0,
                        delta=ChunkDelta(
                            tool_calls=[ToolCallDelta(index=0, function={"arguments": piece})]
                        ),
                    )
                )
                emitted += 1
            result.completion_tokens = estimate_tokens(
                call.function.name + call.function.arguments
            )
            result.finish_reason = "tool_calls"
            yield envelope(ChunkChoice(index=0, delta=ChunkDelta(), finish_reason="tool_calls"))
            return

        text = self._answer_text(request)
        words = text.split(" ") if text else ["ok"]
        produced = 0
        for group_index in range(0, len(words), max(1, self.behavior.chunk_words)):
            group = words[group_index : group_index + max(1, self.behavior.chunk_words)]
            piece = (" " if group_index else "") + " ".join(group)
            if fault.break_stream_after is not None and emitted >= fault.break_stream_after:
                result.completion_tokens = estimate_tokens(text[:produced])
                raise StreamInterrupted(f"{self.name}: injected stream break")
            await self._sleep_ms(fault.chunk_delay_ms)
            yield envelope(ChunkChoice(index=0, delta=ChunkDelta(content=piece)))
            emitted += 1
            produced += len(piece)

        result.completion_tokens = estimate_tokens(text)
        result.finish_reason = "stop"
        yield envelope(ChunkChoice(index=0, delta=ChunkDelta(), finish_reason="stop"))


def _chunks(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]
