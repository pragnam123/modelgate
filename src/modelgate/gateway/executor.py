"""Provider execution: retries, circuit breaking and fallback.

The invariant that shapes this module: **once a single token has been streamed
to the client, the gateway may not switch providers.** A client that has begun
receiving a sentence cannot have the rest of it answered by a different model
without producing incoherent output, and it cannot be silently restarted
because the bytes are already gone. So the streaming path tracks
`first_token_sent` and, from that moment, degrades to "finish or fail" rather
than "finish or fall back".
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from modelgate.providers.base import (
    Provider,
    ProviderError,
    ProviderModel,
    ServerError,
    StreamResult,
)
from modelgate.providers.registry import Registry
from modelgate.resilience.circuit import CircuitBreaker
from modelgate.resilience.retry import AttemptRecord, RetryPolicy, retry_async
from modelgate.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChunkChoice,
    ChunkDelta,
)


class CircuitOpen(ProviderError):
    retryable = False
    status_code = 503
    kind = "circuit_open"


class AllProvidersFailed(Exception):
    """Every candidate was tried and none succeeded."""

    def __init__(self, attempts: list[str], last: Exception | None) -> None:
        self.attempts = attempts
        self.last = last
        super().__init__(
            "all providers failed: " + "; ".join(attempts) if attempts else "no providers tried"
        )

    @property
    def status_code(self) -> int:
        return getattr(self.last, "status_code", 502)

    @property
    def kind(self) -> str:
        return getattr(self.last, "kind", "all_providers_failed")


@dataclass
class ExecutionLog:
    """Everything the trace writer needs to know about how the call went."""

    provider: str | None = None
    model: ProviderModel | None = None
    attempt_count: int = 0
    fallback_count: int = 0
    ttft_ms: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    aborted_mid_stream: bool = False
    error: Exception | None = None
    notes: list[str] = field(default_factory=list)

    def note(self, message: str) -> None:
        self.notes.append(message)

    @property
    def cost_micros(self) -> int:
        if self.model is None:
            return 0
        return self.model.cost_micros(self.prompt_tokens, self.completion_tokens)


class Executor:
    def __init__(
        self,
        registry: Registry,
        breaker: CircuitBreaker,
        retry_policy: RetryPolicy,
        *,
        request_timeout_s: float = 60.0,
    ) -> None:
        self.registry = registry
        self.breaker = breaker
        self.retry_policy = retry_policy
        self.request_timeout_s = request_timeout_s

    # -- shared helpers ----------------------------------------------------
    async def _admit(self, model: ProviderModel, log: ExecutionLog) -> Provider | None:
        """Ask the breaker for permission; None means skip this candidate."""
        verdict = await self.breaker.acquire(model.key)
        if not verdict.allowed:
            log.note(f"{model.key}: skipped ({verdict.state})")
            return None
        if verdict.state == "half_open":
            log.note(f"{model.key}: half-open probe")
        return self.registry.provider(model.provider)

    # -- buffered path -----------------------------------------------------
    async def execute(
        self, request: ChatCompletionRequest, candidates: list[ProviderModel], log: ExecutionLog
    ) -> ChatCompletionResponse:
        failures: list[str] = []
        last_error: Exception | None = None

        for index, model in enumerate(candidates):
            provider = await self._admit(model, log)
            if provider is None:
                failures.append(f"{model.key}: circuit not admitting")
                last_error = last_error or CircuitOpen(f"{model.key}: circuit open")
                continue

            if index > 0:
                log.fallback_count += 1
                log.note(f"falling back to {model.key}")

            async def call(attempt: int, _model=model, _provider=provider):
                log.attempt_count += 1
                async with asyncio.timeout(self.request_timeout_s):
                    return await _provider.chat(request, _model)

            try:
                response, _ = await retry_async(
                    call,
                    self.retry_policy,
                    on_attempt_failed=lambda rec, m=model: self._on_retry(m, rec, log),
                )
            except TimeoutError as exc:
                await self.breaker.record_failure(model.key)
                failures.append(f"{model.key}: gateway timeout")
                last_error = ServerError(f"{model.key}: timed out after "
                                         f"{self.request_timeout_s}s")
                last_error.__cause__ = exc
                continue
            except ProviderError as exc:
                state, count = await self.breaker.record_failure(model.key)
                log.note(f"{model.key}: failed ({exc.kind}); breaker={state} fails={count}")
                failures.append(f"{model.key}: {exc.kind}")
                last_error = exc
                continue

            await self.breaker.record_success(model.key)
            log.provider = model.provider
            log.model = model
            log.prompt_tokens = response.usage.prompt_tokens
            log.completion_tokens = response.usage.completion_tokens
            log.finish_reason = (
                response.choices[0].finish_reason if response.choices else None
            )
            response.model = model.alias
            return response

        log.error = last_error
        raise AllProvidersFailed(failures, last_error)

    def _on_retry(self, model: ProviderModel, record: AttemptRecord, log: ExecutionLog) -> None:
        log.note(
            f"{model.key}: attempt {record.attempt} failed ({record.error_kind}), "
            f"retrying in {record.delay_s * 1000:.0f}ms"
        )

    # -- streaming path ----------------------------------------------------
    async def execute_stream(
        self, request: ChatCompletionRequest, candidates: list[ProviderModel], log: ExecutionLog
    ) -> AsyncIterator[ChatCompletionChunk]:
        started = time.perf_counter()
        first_token_sent = False
        failures: list[str] = []
        last_error: Exception | None = None

        for index, model in enumerate(candidates):
            provider = await self._admit(model, log)
            if provider is None:
                failures.append(f"{model.key}: circuit not admitting")
                last_error = last_error or CircuitOpen(f"{model.key}: circuit open")
                continue

            if index > 0:
                log.fallback_count += 1
                log.note(f"falling back to {model.key} (no tokens sent yet)")

            for attempt in range(1, self.retry_policy.max_attempts + 1):
                log.attempt_count += 1
                result = StreamResult()
                try:
                    async for chunk in provider.stream(request, model, result):
                        if not first_token_sent:
                            first_token_sent = True
                            log.ttft_ms = int((time.perf_counter() - started) * 1000)
                            log.provider = model.provider
                            log.model = model
                        chunk.model = model.alias
                        yield chunk

                    # Clean completion.
                    await self.breaker.record_success(model.key)
                    log.provider = model.provider
                    log.model = model
                    log.prompt_tokens = result.prompt_tokens
                    log.completion_tokens = result.completion_tokens
                    log.finish_reason = result.finish_reason
                    return

                except ProviderError as exc:
                    state, count = await self.breaker.record_failure(model.key)
                    log.note(
                        f"{model.key}: stream failed ({exc.kind}); "
                        f"breaker={state} fails={count}"
                    )
                    last_error = exc
                    failures.append(f"{model.key}: {exc.kind}")

                    if first_token_sent:
                        # THE INVARIANT. Tokens from this provider are already
                        # on the wire; another provider cannot continue them.
                        log.aborted_mid_stream = True
                        log.error = exc
                        log.prompt_tokens = result.prompt_tokens
                        log.completion_tokens = result.completion_tokens
                        log.note(
                            "aborting: first chunk already streamed, so fallback "
                            "and retry are both forbidden"
                        )
                        yield _error_chunk(model.alias, exc)
                        return

                    retryable = exc.retryable and attempt < self.retry_policy.max_attempts
                    if not retryable:
                        break
                    delay = self.retry_policy.delay_for(attempt, exc.retry_after_s)
                    log.note(
                        f"{model.key}: retrying stream in {delay * 1000:.0f}ms "
                        f"(attempt {attempt})"
                    )
                    await asyncio.sleep(delay)

        log.error = last_error
        raise AllProvidersFailed(failures, last_error)


def _error_chunk(model_alias: str, exc: Exception) -> ChatCompletionChunk:
    """Terminal chunk telling the client the stream died part-way through.

    `finish_reason="error"` is not in the OpenAI schema, which is the point:
    a client must not mistake a truncated answer for a complete one.
    """
    chunk = ChatCompletionChunk(
        id="chatcmpl-aborted",
        model=model_alias,
        choices=[ChunkChoice(index=0, delta=ChunkDelta(), finish_reason="error")],
    )
    payload = chunk.model_dump()
    payload["modelgate_error"] = {
        "message": str(exc),
        "kind": getattr(exc, "kind", "stream_interrupted"),
        "recoverable": False,
        "detail": "stream aborted after first token; provider fallback not permitted",
    }
    return ChatCompletionChunk.model_validate(payload)
