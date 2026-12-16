"""Runs a versioned dataset against a target and reports measured metrics.

Runs in-process against the provider registry rather than over HTTP, so an
eval needs no running server - which is what makes it usable as a CI gate. It
deliberately bypasses the gateway's caches: a cached answer would make a
regression invisible.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modelgate.db.models import Dataset, DatasetItem, Prompt
from modelgate.evaluation.assertions import (
    AssertionResult,
    evaluate_assertion,
    validate_schema,
)
from modelgate.evaluation.judge import Judge
from modelgate.providers.base import ProviderError, ProviderModel
from modelgate.providers.registry import Registry
from modelgate.schemas.openai import ChatCompletionRequest


class EvalError(Exception):
    pass


@dataclass(slots=True)
class Target:
    """What is being evaluated: a model, optionally with a versioned prompt."""

    model: str
    prompt: str | None = None
    prompt_version: int | None = None
    task: str | None = None
    temperature: float | None = 0.0

    def label(self) -> str:
        parts = [self.model]
        if self.prompt:
            parts.append(f"{self.prompt}@{self.prompt_version or 'latest'}")
        return " + ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ItemResult:
    key: str
    passed: bool
    latency_ms: int
    cost_micros: int
    prompt_tokens: int
    completion_tokens: int
    output: str
    assertions: list[dict[str, Any]] = field(default_factory=list)
    judge_score: float | None = None
    judge_reason: str | None = None
    error: str | None = None


@dataclass(slots=True)
class RunMetrics:
    items: int
    passed: int
    errors: int
    pass_rate: float
    total_cost_micros: int
    avg_cost_micros: float
    p50_latency_ms: int
    p95_latency_ms: int
    avg_judge_score: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RunResult:
    target: Target
    metrics: RunMetrics
    items: list[ItemResult]


def _percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


async def load_dataset(
    session: AsyncSession, name: str, version: int | None
) -> tuple[Dataset, list[DatasetItem]]:
    stmt = select(Dataset).where(Dataset.name == name)
    stmt = (
        stmt.where(Dataset.version == version)
        if version is not None
        else stmt.order_by(Dataset.version.desc())
    )
    dataset = (await session.execute(stmt.limit(1))).scalar_one_or_none()
    if dataset is None:
        label = f"{name}@{version}" if version else name
        raise EvalError(f"dataset not found: {label}")
    items = (
        (
            await session.execute(
                select(DatasetItem)
                .where(DatasetItem.dataset_id == dataset.id)
                .order_by(DatasetItem.key)
            )
        )
        .scalars()
        .all()
    )
    if not items:
        raise EvalError(f"dataset {dataset.name}@{dataset.version} has no items")
    return dataset, list(items)


async def load_prompt(
    session: AsyncSession, name: str, version: int | None
) -> Prompt:
    stmt = select(Prompt).where(Prompt.name == name)
    stmt = (
        stmt.where(Prompt.version == version)
        if version is not None
        else stmt.order_by(Prompt.version.desc())
    )
    prompt = (await session.execute(stmt.limit(1))).scalar_one_or_none()
    if prompt is None:
        label = f"{name}@{version}" if version else name
        raise EvalError(f"prompt not found: {label}")
    return prompt


def _resolve_model(registry: Registry, alias: str) -> ProviderModel:
    candidates = registry.models_for_alias(alias)
    if not candidates:
        raise EvalError(
            f"model {alias!r} is not in the provider catalogue "
            f"(known: {', '.join(registry.client_model_ids())})"
        )
    # Deterministic: evals must not vary with router state.
    return sorted(candidates, key=lambda m: m.key)[0]


class EvalRunner:
    def __init__(self, registry: Registry, *, judge: Judge | None = None) -> None:
        self.registry = registry
        self.judge = judge

    async def run(
        self,
        session: AsyncSession,
        target: Target,
        items: list[DatasetItem],
    ) -> RunResult:
        model = _resolve_model(self.registry, target.model)
        provider = self.registry.provider(model.provider)

        system_text: str | None = None
        if target.prompt:
            prompt = await load_prompt(session, target.prompt, target.prompt_version)
            system_text = prompt.template

        results: list[ItemResult] = []
        for item in items:
            results.append(
                await self._run_item(item, target, model, provider, system_text)
            )

        latencies = [r.latency_ms for r in results]
        judged = [r.judge_score for r in results if r.judge_score is not None]
        passed = sum(1 for r in results if r.passed)
        errors = sum(1 for r in results if r.error)
        total_cost = sum(r.cost_micros for r in results)
        metrics = RunMetrics(
            items=len(results),
            passed=passed,
            errors=errors,
            pass_rate=round(passed / len(results), 6) if results else 0.0,
            total_cost_micros=total_cost,
            avg_cost_micros=round(total_cost / len(results), 3) if results else 0.0,
            p50_latency_ms=_percentile(latencies, 0.50),
            p95_latency_ms=_percentile(latencies, 0.95),
            avg_judge_score=round(statistics.fmean(judged), 4) if judged else None,
        )
        return RunResult(target=target, metrics=metrics, items=results)

    async def _run_item(
        self,
        item: DatasetItem,
        target: Target,
        model: ProviderModel,
        provider,
        system_text: str | None,
    ) -> ItemResult:
        messages = list(item.messages)
        if system_text:
            messages = [{"role": "system", "content": system_text}] + [
                m for m in messages if m.get("role") != "system"
            ]

        request = ChatCompletionRequest(
            model=model.alias,
            messages=messages,
            temperature=target.temperature,
            response_format={"type": "json_object"} if item.json_schema else None,
        )

        started = time.perf_counter()
        try:
            response = await provider.chat(request, model)
        except ProviderError as exc:
            return ItemResult(
                key=item.key,
                passed=False,
                latency_ms=int((time.perf_counter() - started) * 1000),
                cost_micros=0,
                prompt_tokens=0,
                completion_tokens=0,
                output="",
                error=f"{exc.kind}: {exc}",
            )
        latency_ms = int((time.perf_counter() - started) * 1000)
        cost_micros = model.cost_micros(
            response.usage.prompt_tokens, response.usage.completion_tokens
        )
        output = (
            (response.choices[0].message.content or "") if response.choices else ""
        )

        checks: list[AssertionResult] = []
        if item.json_schema:
            checks.append(validate_schema(response, item.json_schema))
        for spec in item.assertions or []:
            checks.append(
                evaluate_assertion(
                    spec, response, latency_ms=latency_ms, cost_micros=cost_micros
                )
            )

        judge_score: float | None = None
        judge_reason: str | None = None
        if self.judge is not None:
            question = next(
                (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            expected = ""
            if item.expected:
                expected = str(item.expected.get("answer", item.expected))
            verdict = await self.judge.grade(
                question=str(question), expected=expected, answer=output
            )
            judge_score = verdict.score
            judge_reason = verdict.reason

        return ItemResult(
            key=item.key,
            passed=all(c.passed for c in checks) if checks else True,
            latency_ms=latency_ms,
            cost_micros=cost_micros,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            output=output[:500],
            assertions=[asdict(c) for c in checks],
            judge_score=judge_score,
            judge_reason=judge_reason,
        )
