"""Deterministic model selection with an auditable reason for every decision.

The router is pure and synchronous: circuit-breaker state is passed in rather
than fetched here. That keeps selection logic unit-testable without Redis, and
means the same inputs always yield the same route.
"""

from __future__ import annotations

from dataclasses import dataclass

from modelgate.providers.base import ProviderModel, estimate_prompt_tokens
from modelgate.providers.registry import Registry
from modelgate.routing.config import RoutingConfig, TaskProfile, Weights
from modelgate.schemas.openai import ChatCompletionRequest


class NoCandidateError(Exception):
    """No model can serve the request. Carries the reason for the 4xx body."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.message = message
        self.reason = reason


@dataclass(slots=True)
class ScoredModel:
    model: ProviderModel
    score: float
    cost_component: float
    latency_component: float
    quality_component: float
    est_cost_micros: int
    est_latency_ms: int


@dataclass(slots=True)
class RouteDecision:
    task: str
    candidates: list[ProviderModel]
    scored: list[ScoredModel]
    excluded: list[tuple[str, str]]
    required_features: frozenset[str]
    prompt_tokens: int
    reserved_output_tokens: int
    reason: str
    requested_model: str

    @property
    def primary(self) -> ProviderModel:
        return self.candidates[0]

    @property
    def fallbacks(self) -> list[ProviderModel]:
        return self.candidates[1:]

    def est_cost_micros(self) -> int:
        return self.scored[0].est_cost_micros if self.scored else 0


def required_features(request: ChatCompletionRequest) -> frozenset[str]:
    features: set[str] = set()
    if request.stream:
        features.add("streaming")
    if request.wants_tools:
        features.add("tools")
    if request.wants_json:
        features.add("json_mode")
    if _has_image_part(request):
        features.add("vision")
    return frozenset(features)


def _has_image_part(request: ChatCompletionRequest) -> bool:
    for message in request.messages:
        if isinstance(message.content, list):
            for part in message.content:
                if isinstance(part, dict) and part.get("type") in (
                    "image_url",
                    "input_image",
                    "image",
                ):
                    return True
    return False


def _normalise_lower_is_better(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [1.0] * len(values)
    return [(hi - v) / (hi - lo) for v in values]


def _normalise_higher_is_better(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [1.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


@dataclass
class Router:
    registry: Registry
    config: RoutingConfig
    default_reserved_output_tokens: int = 1024

    # circuit_states maps "provider/model" -> "closed" | "open" | "half_open"
    def route(
        self,
        request: ChatCompletionRequest,
        *,
        circuit_states: dict[str, str] | None = None,
        max_fallbacks: int | None = None,
    ) -> RouteDecision:
        circuit_states = circuit_states or {}
        options = request.modelgate
        task = (options.task if options else None) or self.config.default_task
        profile = self.config.profile(task)
        needed = required_features(request) | profile.require_features
        prompt_tokens = estimate_prompt_tokens(request)
        reserved_out = request.effective_max_tokens or self.default_reserved_output_tokens
        excluded: list[tuple[str, str]] = []
        steps: list[str] = []

        pool, pool_note = self._resolve_pool(request.model)
        steps.append(pool_note)

        # --- filters, each recording why a model was dropped ---------------
        stage: list[ProviderModel] = []
        for model in pool:
            missing = needed - model.features
            if missing:
                excluded.append((model.key, f"missing feature(s): {','.join(sorted(missing))}"))
                continue
            stage.append(model)
        after_features = list(stage)

        stage = []
        needed_ctx = prompt_tokens + reserved_out
        for model in after_features:
            if model.context_window < needed_ctx:
                excluded.append(
                    (
                        model.key,
                        f"context window {model.context_window} < {needed_ctx} "
                        f"({prompt_tokens} prompt + {reserved_out} reserved out)",
                    )
                )
                continue
            stage.append(model)
        after_context = list(stage)

        stage = []
        for model in after_context:
            if model.quality < profile.min_quality:
                excluded.append(
                    (model.key, f"quality {model.quality:.2f} < task minimum "
                                f"{profile.min_quality:.2f}")
                )
                continue
            stage.append(model)
        after_quality = list(stage)

        latency_budget = options.max_latency_ms if options else None
        stage = []
        for model in after_quality:
            if (
                latency_budget
                and self.config.hard_latency_filter
                and model.typical_latency_ms > latency_budget
            ):
                excluded.append(
                    (model.key, f"typical latency {model.typical_latency_ms}ms exceeds "
                                f"budget {latency_budget}ms")
                )
                continue
            stage.append(model)
        after_latency = list(stage)

        cost_budget = options.max_cost_micros if options else None
        stage = []
        for model in after_latency:
            est = model.cost_micros(prompt_tokens, reserved_out)
            if cost_budget is not None and est > cost_budget:
                excluded.append(
                    (model.key, f"estimated cost {est} µUSD exceeds budget {cost_budget} µUSD")
                )
                continue
            stage.append(model)
        after_cost = list(stage)

        stage = []
        for model in after_cost:
            state = circuit_states.get(model.key, "closed")
            if state == "open":
                excluded.append((model.key, "circuit open"))
                continue
            stage.append(model)
        survivors = stage

        steps.append(f"required features=[{','.join(sorted(needed)) or 'none'}]")
        steps.append(f"prompt~{prompt_tokens} tok + {reserved_out} reserved out")
        steps.append(
            f"filters kept {len(survivors)}/{len(pool)} "
            f"(features {len(after_features)}, context {len(after_context)}, "
            f"quality {len(after_quality)}, latency {len(after_latency)}, "
            f"cost {len(after_cost)}, breaker {len(survivors)})"
        )

        if not survivors:
            reason = self._render_reason(
                task, profile.weights, steps, excluded, [], request.model
            )
            raise NoCandidateError(
                f"no provider can serve model {request.model!r} for task {task!r}", reason
            )

        scored = self._score(survivors, profile, prompt_tokens, reserved_out)
        scored = self._apply_preferences(scored, profile)

        limit = self.config.max_fallbacks if max_fallbacks is None else max_fallbacks
        chosen = scored[: limit + 1]
        reason = self._render_reason(
            task, profile.weights, steps, excluded, chosen, request.model
        )
        return RouteDecision(
            task=task,
            candidates=[s.model for s in chosen],
            scored=chosen,
            excluded=excluded,
            required_features=needed,
            prompt_tokens=prompt_tokens,
            reserved_output_tokens=reserved_out,
            reason=reason,
            requested_model=request.model,
        )

    # -- internals ---------------------------------------------------------
    def _resolve_pool(self, requested: str) -> tuple[list[ProviderModel], str]:
        exact = self.registry.models_for_alias(requested)
        if exact:
            return exact, (
                f"requested={requested!r} matched alias -> {len(exact)} "
                f"provider(s) serving it"
            )
        virtual = self.registry.virtual.get(requested)
        if virtual is not None:
            pool = self.registry.enabled_models
            if virtual.allow:
                pool = [m for m in pool if m.key in virtual.allow]
            if virtual.deny:
                pool = [m for m in pool if m.key not in virtual.deny]
            if virtual.tasks:
                pool = [m for m in pool if not m.tasks or m.tasks & virtual.tasks]
            return pool, (
                f"requested={requested!r} is a virtual model -> {len(pool)} "
                f"catalogue model(s) in scope"
            )
        known = ", ".join(self.registry.client_model_ids())
        raise NoCandidateError(
            f"unknown model {requested!r}",
            f"requested={requested!r} is not a configured alias or virtual model. "
            f"Known: {known}",
        )

    def _score(
        self,
        models: list[ProviderModel],
        profile: TaskProfile,
        prompt_tokens: int,
        reserved_out: int,
    ) -> list[ScoredModel]:
        weights = profile.weights.normalised()
        costs = [float(m.cost_micros(prompt_tokens, reserved_out)) for m in models]
        latencies = [float(m.typical_latency_ms) for m in models]
        qualities = [m.quality for m in models]

        cost_n = _normalise_lower_is_better(costs)
        latency_n = _normalise_lower_is_better(latencies)
        quality_n = _normalise_higher_is_better(qualities)

        scored = [
            ScoredModel(
                model=model,
                score=weights.cost * c + weights.latency * lat + weights.quality * q,
                cost_component=c,
                latency_component=lat,
                quality_component=q,
                est_cost_micros=int(costs[i]),
                est_latency_ms=int(latencies[i]),
            )
            for i, (model, c, lat, q) in enumerate(
                zip(models, cost_n, latency_n, quality_n, strict=True)
            )
        ]
        # Deterministic ordering: score desc, then cheaper, then faster, then key.
        scored.sort(
            key=lambda s: (-s.score, s.est_cost_micros, s.est_latency_ms, s.model.key)
        )
        return scored

    @staticmethod
    def _apply_preferences(
        scored: list[ScoredModel], profile: TaskProfile
    ) -> list[ScoredModel]:
        if not profile.prefer:
            return scored
        order = {key: i for i, key in enumerate(profile.prefer)}
        scored.sort(
            key=lambda s: (
                order.get(s.model.key, order.get(s.model.alias, len(order))),
                -s.score,
            )
        )
        return scored

    @staticmethod
    def _render_reason(
        task: str,
        weights: Weights,
        steps: list[str],
        excluded: list[tuple[str, str]],
        chosen: list[ScoredModel],
        requested: str,
    ) -> str:
        parts = [f"task={task} [{weights.describe()}]", *steps]
        if excluded:
            # Included on the failure path too: when nothing survives, the
            # per-model reason is the whole diagnostic.
            parts.append(
                "excluded " + "; ".join(f"{key} ({why})" for key, why in excluded)
            )
        if chosen:
            winner = chosen[0]
            parts.append(
                f"chose {winner.model.key} score={winner.score:.3f} "
                f"[cost_n={winner.cost_component:.2f} "
                f"latency_n={winner.latency_component:.2f} "
                f"quality_n={winner.quality_component:.2f}] "
                f"est_cost={winner.est_cost_micros} µUSD "
                f"est_latency={winner.est_latency_ms}ms"
            )
            if len(chosen) > 1:
                parts.append(
                    "fallbacks: "
                    + ", ".join(f"{s.model.key}({s.score:.3f})" for s in chosen[1:])
                )
            else:
                parts.append("fallbacks: none")
        else:
            parts.append(f"no candidate for {requested!r}")
        return "; ".join(parts)


@dataclass
class RouterFactory:
    """Keeps registry + routing config together for app state."""

    registry: Registry
    config: RoutingConfig
    reserved_output_tokens: int = 1024

    def build(self) -> Router:
        return Router(
            registry=self.registry,
            config=self.config,
            default_reserved_output_tokens=self.reserved_output_tokens,
        )
