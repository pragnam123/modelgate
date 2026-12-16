"""Routing: the right model for the request, and a reason you can read.

The router is pure and synchronous, so these are plain unit tests - no
database, no Redis, no provider calls.
"""

from __future__ import annotations

from typing import Any

import pytest

from modelgate.providers.registry import ConfigError, load_registry_from_dict
from modelgate.routing.config import (
    RoutingConfigError,
    Weights,
    load_routing_config_from_dict,
)
from modelgate.routing.router import NoCandidateError, Router, required_features
from modelgate.schemas.openai import ChatCompletionRequest
from tests.conftest import chat_body, fake_model

CATALOGUE: dict[str, Any] = {
    "providers": [
        {
            "name": "cheap",
            "type": "fake",
            "models": [
                fake_model(
                    "small",
                    context_window=16000,
                    input_price=0.05,
                    output_price=0.15,
                    features=["streaming", "tools", "json_mode"],
                    quality=0.40,
                    latency_ms=50,
                )
            ],
        },
        {
            "name": "mid",
            "type": "fake",
            "models": [
                fake_model(
                    "medium",
                    context_window=128000,
                    input_price=0.50,
                    output_price=1.50,
                    features=["streaming", "tools", "json_mode", "long_context"],
                    quality=0.72,
                    latency_ms=200,
                )
            ],
        },
        {
            "name": "premium",
            "type": "fake",
            "models": [
                fake_model(
                    "large",
                    context_window=200000,
                    input_price=3.0,
                    output_price=15.0,
                    features=["streaming", "tools", "json_mode", "vision", "long_context"],
                    quality=0.95,
                    latency_ms=800,
                )
            ],
        },
    ],
    "virtual_models": {"auto": {}, "auto-cheap": {"deny": ["premium/large"]}},
}

ROUTING: dict[str, Any] = {
    "default_task": "chat",
    "weights": {"cost": 0.35, "latency": 0.25, "quality": 0.40},
    "max_fallbacks": 3,
    "tasks": {
        "classify": {"weights": {"cost": 0.9, "latency": 0.05, "quality": 0.05}},
        "code": {"weights": {"cost": 0.1, "latency": 0.1, "quality": 0.8}},
        "judge": {
            "weights": {"cost": 0.1, "latency": 0.1, "quality": 0.8},
            "min_quality": 0.80,
        },
        "vision": {"require_features": ["vision"]},
        "realtime": {"weights": {"cost": 0.1, "latency": 0.8, "quality": 0.1}},
    },
}


@pytest.fixture
def router() -> Router:
    return Router(
        load_registry_from_dict(CATALOGUE), load_routing_config_from_dict(ROUTING)
    )


def _route(router: Router, **kwargs: Any):
    return router.route(ChatCompletionRequest.model_validate(chat_body(**kwargs)))


# --------------------------------------------------------------------------
# task-driven selection
# --------------------------------------------------------------------------
def test_cost_weighted_task_picks_the_cheapest(router: Router) -> None:
    decision = _route(router, modelgate={"task": "classify"})
    assert decision.primary.key == "cheap/small"
    assert decision.task == "classify"


def test_quality_weighted_task_picks_the_strongest(router: Router) -> None:
    decision = _route(router, modelgate={"task": "code"})
    assert decision.primary.key == "premium/large"


def test_latency_weighted_task_picks_the_fastest(router: Router) -> None:
    decision = _route(router, modelgate={"task": "realtime"})
    assert decision.primary.key == "cheap/small"


def test_unknown_task_falls_back_to_base_weights(router: Router) -> None:
    decision = _route(router, modelgate={"task": "some-new-product-surface"})
    assert decision.task == "some-new-product-surface"
    assert decision.primary is not None


def test_min_quality_filters_weak_models(router: Router) -> None:
    decision = _route(router, modelgate={"task": "judge"})
    assert decision.primary.key == "premium/large"
    assert any("task minimum" in why for _, why in decision.excluded)
    kept = {model.key for model in decision.candidates}
    assert "cheap/small" not in kept and "mid/medium" not in kept


# --------------------------------------------------------------------------
# feature and capacity filters
# --------------------------------------------------------------------------
def test_required_features_are_derived_from_the_request() -> None:
    request = ChatCompletionRequest.model_validate(
        chat_body(
            stream=True,
            tools=[{"type": "function", "function": {"name": "f"}}],
            response_format={"type": "json_object"},
        )
    )
    assert required_features(request) == frozenset({"streaming", "tools", "json_mode"})


def test_vision_request_excludes_models_without_vision(router: Router) -> None:
    decision = router.route(
        ChatCompletionRequest.model_validate(
            {
                "model": "auto",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this?"},
                            {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
                        ],
                    }
                ],
            }
        )
    )
    assert decision.primary.key == "premium/large"
    assert "vision" in decision.required_features
    excluded = dict(decision.excluded)
    assert "cheap/small" in excluded
    assert "vision" in excluded["cheap/small"]


def test_large_prompt_excludes_small_context_windows(router: Router) -> None:
    # ~4 chars per token, so 100k characters is ~25k tokens.
    decision = _route(router, content="x" * 100_000, max_tokens=1000)
    assert decision.primary.key in ("mid/medium", "premium/large")
    excluded = dict(decision.excluded)
    assert "cheap/small" in excluded
    assert "context window" in excluded["cheap/small"]


def test_reserved_output_counts_against_the_context_window(router: Router) -> None:
    decision = _route(router, content="hello", max_tokens=20_000)
    excluded = dict(decision.excluded)
    assert "cheap/small" in excluded, "16k window cannot hold a 20k reservation"
    assert "20000 reserved out" in excluded["cheap/small"]


def test_no_candidate_raises_with_a_readable_reason(router: Router) -> None:
    with pytest.raises(NoCandidateError) as excinfo:
        _route(router, content="x" * 2_000_000)
    assert "context window" in excinfo.value.reason
    assert "no candidate" in excinfo.value.reason


def test_unknown_model_lists_what_is_available(router: Router) -> None:
    with pytest.raises(NoCandidateError) as excinfo:
        _route(router, model="gpt-9")
    assert "not a configured alias" in excinfo.value.reason
    assert "auto" in excinfo.value.reason


# --------------------------------------------------------------------------
# constraints and virtual models
# --------------------------------------------------------------------------
def test_cost_ceiling_excludes_expensive_models(router: Router) -> None:
    decision = _route(router, modelgate={"task": "code", "max_cost_micros": 2000})
    excluded = dict(decision.excluded)
    assert "premium/large" in excluded
    assert "exceeds budget" in excluded["premium/large"]
    assert decision.primary.key != "premium/large"


def test_latency_ceiling_excludes_slow_models(router: Router) -> None:
    decision = _route(router, modelgate={"task": "code", "max_latency_ms": 100})
    assert decision.primary.key == "cheap/small"
    excluded = dict(decision.excluded)
    assert "premium/large" in excluded
    assert "exceeds budget" in excluded["premium/large"]


def test_virtual_model_deny_list_is_honoured(router: Router) -> None:
    decision = _route(router, model="auto-cheap", modelgate={"task": "code"})
    assert {m.key for m in decision.candidates}.isdisjoint({"premium/large"})


def test_explicit_alias_pins_the_model(router: Router) -> None:
    decision = _route(router, model="small", modelgate={"task": "code"})
    assert decision.primary.key == "cheap/small"
    assert decision.fallbacks == []


def test_open_circuit_removes_a_candidate(router: Router) -> None:
    request = ChatCompletionRequest.model_validate(chat_body(modelgate={"task": "code"}))
    decision = router.route(request, circuit_states={"premium/large": "open"})
    assert decision.primary.key == "mid/medium"
    assert ("premium/large", "circuit open") in decision.excluded


def test_half_open_circuit_still_admits_a_probe(router: Router) -> None:
    request = ChatCompletionRequest.model_validate(chat_body(modelgate={"task": "code"}))
    decision = router.route(request, circuit_states={"premium/large": "half_open"})
    assert decision.primary.key == "premium/large"


# --------------------------------------------------------------------------
# determinism, fallbacks and the reason string
# --------------------------------------------------------------------------
def test_routing_is_deterministic(router: Router) -> None:
    keys = {
        tuple(m.key for m in _route(router, modelgate={"task": "chat"}).candidates)
        for _ in range(25)
    }
    assert len(keys) == 1


def test_fallback_count_is_capped(router: Router) -> None:
    decision = router.route(
        ChatCompletionRequest.model_validate(chat_body()), max_fallbacks=1
    )
    assert len(decision.candidates) == 2


def test_zero_fallbacks_yields_only_the_winner(router: Router) -> None:
    decision = router.route(
        ChatCompletionRequest.model_validate(chat_body()), max_fallbacks=0
    )
    assert len(decision.candidates) == 1
    assert "fallbacks: none" in decision.reason


def test_reason_records_the_whole_decision(router: Router) -> None:
    decision = _route(router, modelgate={"task": "code"}, stream=True)
    reason = decision.reason
    assert "task=code" in reason
    assert "cost=0.10" in reason and "quality=0.80" in reason
    assert "required features=[streaming]" in reason
    assert "filters kept" in reason
    assert "chose premium/large" in reason
    assert "est_cost=" in reason and "est_latency=" in reason
    assert "fallbacks:" in reason


# --------------------------------------------------------------------------
# configuration validation
# --------------------------------------------------------------------------
def test_unknown_feature_is_rejected_at_load_time() -> None:
    bad = {
        "providers": [
            {"name": "p", "type": "fake", "models": [fake_model("m", features=["telepathy"])]}
        ]
    }
    with pytest.raises(ConfigError, match="unknown features"):
        load_registry_from_dict(bad)


def test_missing_price_is_rejected() -> None:
    bad = {
        "providers": [
            {
                "name": "p",
                "type": "fake",
                "models": [{"name": "m", "context_window": 100, "input_price_per_mtok": 1.0}],
            }
        ]
    }
    with pytest.raises(ConfigError, match="output_price_per_mtok"):
        load_registry_from_dict(bad)


def test_duplicate_provider_name_is_rejected() -> None:
    bad = {
        "providers": [
            {"name": "p", "type": "fake", "models": [fake_model("a")]},
            {"name": "p", "type": "fake", "models": [fake_model("b")]},
        ]
    }
    with pytest.raises(ConfigError, match="duplicate provider"):
        load_registry_from_dict(bad)


def test_virtual_name_colliding_with_an_alias_is_rejected() -> None:
    bad = {
        "providers": [{"name": "p", "type": "fake", "models": [fake_model("m")]}],
        "virtual_models": {"m": {}},
    }
    with pytest.raises(ConfigError, match="collide"):
        load_registry_from_dict(bad)


def test_unknown_provider_type_is_rejected() -> None:
    bad = {"providers": [{"name": "p", "type": "quantum", "models": [fake_model("m")]}]}
    with pytest.raises(ConfigError, match="unknown type"):
        load_registry_from_dict(bad)


def test_zero_weights_are_rejected() -> None:
    with pytest.raises(RoutingConfigError):
        Weights(0, 0, 0).normalised()


def test_out_of_range_min_quality_is_rejected() -> None:
    with pytest.raises(RoutingConfigError, match="min_quality"):
        load_routing_config_from_dict({"tasks": {"t": {"min_quality": 1.5}}})


def test_cost_is_integral_micro_usd() -> None:
    registry = load_registry_from_dict(CATALOGUE)
    model = registry.model_by_key("premium/large")
    assert model is not None
    # 3.00 USD/Mtok in, 15.00 USD/Mtok out: 1000 in + 500 out
    # = 1000*3 + 500*15 = 10,500 micro-USD = $0.0105
    assert model.cost_micros(1000, 500) == 10_500
