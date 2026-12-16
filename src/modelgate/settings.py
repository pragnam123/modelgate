"""Runtime configuration, loaded from environment with MODELGATE_ prefix."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MODELGATE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- storage -------------------------------------------------------
    database_url: str = "postgresql+asyncpg://postgres@127.0.0.1:5432/modelgate"
    redis_url: str = "redis://127.0.0.1:6379/0"

    # --- config files --------------------------------------------------
    providers_file: Path = REPO_ROOT / "config" / "providers.yaml"
    routing_file: Path = REPO_ROOT / "config" / "routing.yaml"

    # --- caching -------------------------------------------------------
    exact_cache_enabled: bool = True
    exact_cache_ttl_s: int = 3600
    # Semantic cache is opt-in: it can return a response that was generated
    # for a *different* prompt, which is not always acceptable.
    semantic_cache_enabled: bool = False
    semantic_cache_ttl_s: int = 86400
    semantic_similarity_threshold: float = 0.95
    semantic_cache_max_prompt_chars: int = 8000

    # --- embeddings ----------------------------------------------------
    # "hashing" needs no network and is deterministic, so CI can exercise the
    # semantic-cache machinery. "fastembed" is the production choice.
    embedder: Literal["hashing", "fastembed"] = "hashing"
    embedding_dim: int = 384
    fastembed_model: str = "BAAI/bge-small-en-v1.5"

    # --- resilience ----------------------------------------------------
    retry_max_attempts: int = 3
    retry_base_delay_s: float = 0.2
    retry_max_delay_s: float = 8.0
    request_timeout_s: float = 60.0
    connect_timeout_s: float = 5.0
    circuit_failure_threshold: int = 5
    circuit_window_s: int = 60
    circuit_open_s: int = 30
    circuit_half_open_max_calls: int = 1
    max_fallbacks: int = 3

    # --- budgets / limits ----------------------------------------------
    default_rate_limit_rpm: int = 600
    default_rate_limit_tpm: int = 200_000
    # Tokens assumed for the completion when reserving budget up front.
    budget_reserve_completion_tokens: int = 1024

    # --- privacy / telemetry -------------------------------------------
    redact_prompts: bool = True
    prompt_preview_chars: int = 200
    otel_enabled: bool = False
    otel_exporter_otlp_endpoint: str | None = None
    otel_service_name: str = "modelgate"
    otel_console_export: bool = False

    # --- server ---------------------------------------------------------
    expose_route_reason_header: bool = True
    debug_echo_route: bool = False
    admin_token: str | None = None

    @field_validator("semantic_similarity_threshold")
    @classmethod
    def _threshold_range(cls, v: float) -> float:
        if not 0.0 < v <= 1.0:
            raise ValueError("semantic_similarity_threshold must be in (0, 1]")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
