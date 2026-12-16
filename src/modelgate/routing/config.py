"""Routing policy loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class RoutingConfigError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Weights:
    cost: float = 0.35
    latency: float = 0.25
    quality: float = 0.40

    def normalised(self) -> Weights:
        total = self.cost + self.latency + self.quality
        if total <= 0:
            raise RoutingConfigError("routing weights must sum to more than zero")
        return Weights(self.cost / total, self.latency / total, self.quality / total)

    def describe(self) -> str:
        return f"cost={self.cost:.2f} latency={self.latency:.2f} quality={self.quality:.2f}"


@dataclass(frozen=True, slots=True)
class TaskProfile:
    name: str
    weights: Weights = field(default_factory=Weights)
    require_features: frozenset[str] = frozenset()
    min_quality: float = 0.0
    prefer: tuple[str, ...] = ()


@dataclass
class RoutingConfig:
    default_task: str = "chat"
    base_weights: Weights = field(default_factory=Weights)
    max_fallbacks: int = 3
    hard_latency_filter: bool = True
    tasks: dict[str, TaskProfile] = field(default_factory=dict)

    def profile(self, task: str | None) -> TaskProfile:
        name = task or self.default_task
        if name in self.tasks:
            return self.tasks[name]
        # Unknown task names are not an error: they fall back to base weights,
        # so callers can tag traffic freely without redeploying config.
        return TaskProfile(name=name, weights=self.base_weights)


def _weights(raw: dict[str, Any] | None, fallback: Weights) -> Weights:
    if not raw:
        return fallback
    return Weights(
        cost=float(raw.get("cost", fallback.cost)),
        latency=float(raw.get("latency", fallback.latency)),
        quality=float(raw.get("quality", fallback.quality)),
    )


def load_routing_config_from_dict(data: dict[str, Any]) -> RoutingConfig:
    base = _weights(data.get("weights"), Weights())
    config = RoutingConfig(
        default_task=str(data.get("default_task", "chat")),
        base_weights=base,
        max_fallbacks=int(data.get("max_fallbacks", 3)),
        hard_latency_filter=bool(data.get("hard_latency_filter", True)),
    )
    if config.max_fallbacks < 0:
        raise RoutingConfigError("max_fallbacks cannot be negative")
    for name, raw in (data.get("tasks") or {}).items():
        raw = raw or {}
        min_quality = float(raw.get("min_quality", 0.0))
        if not 0.0 <= min_quality <= 1.0:
            raise RoutingConfigError(f"task {name}: min_quality must be within 0..1")
        config.tasks[name] = TaskProfile(
            name=name,
            weights=_weights(raw.get("weights"), base),
            require_features=frozenset(raw.get("require_features") or ()),
            min_quality=min_quality,
            prefer=tuple(raw.get("prefer") or ()),
        )
    return config


def load_routing_config(path: str | Path) -> RoutingConfig:
    path = Path(path)
    if not path.exists():
        raise RoutingConfigError(f"routing config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return load_routing_config_from_dict(yaml.safe_load(handle) or {})
