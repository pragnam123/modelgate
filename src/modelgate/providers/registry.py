"""Loads providers, models and prices from YAML into a usable registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from modelgate.providers.base import Provider, ProviderConfig, ProviderModel
from modelgate.providers.fake import FakeProvider
from modelgate.providers.openai_compat import OpenAICompatProvider

PROVIDER_TYPES: dict[str, type[Provider]] = {
    "fake": FakeProvider,
    "openai": OpenAICompatProvider,
    "openai_compat": OpenAICompatProvider,
}

# Features a model may declare. Requests ask for a subset of these.
KNOWN_FEATURES = {"streaming", "tools", "json_mode", "vision", "long_context"}


class ConfigError(ValueError):
    pass


@dataclass
class VirtualModel:
    """A client-facing name that the router resolves to real models."""

    name: str
    tasks: frozenset[str] = frozenset()
    allow: frozenset[str] = frozenset()   # restrict to these provider/model keys
    deny: frozenset[str] = frozenset()


@dataclass
class Registry:
    providers: dict[str, Provider] = field(default_factory=dict)
    models: list[ProviderModel] = field(default_factory=list)
    virtual: dict[str, VirtualModel] = field(default_factory=dict)

    def provider(self, name: str) -> Provider:
        try:
            return self.providers[name]
        except KeyError as exc:
            raise ConfigError(f"unknown provider: {name}") from exc

    @property
    def enabled_models(self) -> list[ProviderModel]:
        return [m for m in self.models if m.enabled]

    def models_for_alias(self, alias: str) -> list[ProviderModel]:
        """Exact alias match; several providers may serve the same alias."""
        return [m for m in self.enabled_models if m.alias == alias]

    def model_by_key(self, key: str) -> ProviderModel | None:
        for model in self.models:
            if model.key == key:
                return model
        return None

    def client_model_ids(self) -> list[str]:
        ids = {m.alias for m in self.enabled_models} | set(self.virtual)
        return sorted(ids)

    async def aclose(self) -> None:
        for provider in self.providers.values():
            await provider.aclose()


def _as_frozenset(value: Any, field_name: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        return frozenset({value})
    if isinstance(value, list):
        return frozenset(str(v) for v in value)
    raise ConfigError(f"{field_name} must be a string or list, got {type(value).__name__}")


def _build_model(provider_name: str, raw: dict[str, Any]) -> ProviderModel:
    if "name" not in raw:
        raise ConfigError(f"provider {provider_name}: a model is missing 'name'")
    name = str(raw["name"])
    alias = str(raw.get("alias", name))
    features = _as_frozenset(raw.get("features"), "features")
    unknown = features - KNOWN_FEATURES
    if unknown:
        raise ConfigError(
            f"provider {provider_name}/{name}: unknown features {sorted(unknown)}; "
            f"known features are {sorted(KNOWN_FEATURES)}"
        )
    for required in ("context_window", "input_price_per_mtok", "output_price_per_mtok"):
        if required not in raw:
            raise ConfigError(f"provider {provider_name}/{name}: missing '{required}'")
    quality = float(raw.get("quality", 0.5))
    if not 0.0 <= quality <= 1.0:
        raise ConfigError(f"provider {provider_name}/{name}: quality must be within 0..1")
    return ProviderModel(
        provider=provider_name,
        name=name,
        alias=alias,
        context_window=int(raw["context_window"]),
        max_output_tokens=int(raw.get("max_output_tokens", 4096)),
        input_price_per_mtok=float(raw["input_price_per_mtok"]),
        output_price_per_mtok=float(raw["output_price_per_mtok"]),
        features=features,
        quality=quality,
        typical_latency_ms=int(raw.get("typical_latency_ms", 500)),
        tasks=_as_frozenset(raw.get("tasks"), "tasks"),
        enabled=bool(raw.get("enabled", True)),
    )


def load_registry_from_dict(data: dict[str, Any]) -> Registry:
    registry = Registry()
    providers_raw = data.get("providers")
    if not providers_raw:
        raise ConfigError("config must define at least one provider under 'providers'")

    seen_keys: set[str] = set()
    for raw in providers_raw:
        name = raw.get("name")
        if not name:
            raise ConfigError("every provider needs a 'name'")
        if name in registry.providers:
            raise ConfigError(f"duplicate provider name: {name}")
        ptype = raw.get("type", "openai_compat")
        if ptype not in PROVIDER_TYPES:
            raise ConfigError(
                f"provider {name}: unknown type {ptype!r}; "
                f"supported: {sorted(PROVIDER_TYPES)}"
            )
        config = ProviderConfig(
            name=name,
            type=ptype,
            base_url=raw.get("base_url"),
            api_key_env=raw.get("api_key_env"),
            timeout_s=raw.get("timeout_s"),
            options=raw.get("options") or {},
        )
        registry.providers[name] = PROVIDER_TYPES[ptype](config)

        for model_raw in raw.get("models") or []:
            model = _build_model(name, model_raw)
            if model.key in seen_keys:
                raise ConfigError(f"duplicate model key: {model.key}")
            seen_keys.add(model.key)
            registry.models.append(model)

    if not registry.models:
        raise ConfigError("config defines providers but no models")

    for vname, vraw in (data.get("virtual_models") or {}).items():
        vraw = vraw or {}
        registry.virtual[vname] = VirtualModel(
            name=vname,
            tasks=_as_frozenset(vraw.get("tasks"), "tasks"),
            allow=_as_frozenset(vraw.get("allow"), "allow"),
            deny=_as_frozenset(vraw.get("deny"), "deny"),
        )

    collisions = set(registry.virtual) & {m.alias for m in registry.models}
    if collisions:
        raise ConfigError(
            f"virtual model names collide with real model aliases: {sorted(collisions)}"
        )
    return registry


def load_registry(path: str | Path) -> Registry:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"providers config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return load_registry_from_dict(data)
