"""OpenTelemetry wiring.

Tracing is opt-in. When disabled the module still hands back a real tracer
object from the API-only no-op provider, so call sites never branch on
whether telemetry is configured.
"""

from __future__ import annotations

import logging

from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

from modelgate.settings import Settings

logger = logging.getLogger(__name__)

# Span attribute names, kept in one place so the dashboard and tests agree.
ATTR_TENANT = "modelgate.tenant_id"
ATTR_REQUEST_ID = "modelgate.request_id"
ATTR_REQUESTED_MODEL = "modelgate.requested_model"
ATTR_PROVIDER = "modelgate.provider"
ATTR_MODEL = "modelgate.model"
ATTR_ROUTE_REASON = "modelgate.route_reason"
ATTR_TASK = "modelgate.task"
ATTR_CACHE_STATUS = "modelgate.cache_status"
ATTR_PROMPT_TOKENS = "modelgate.prompt_tokens"
ATTR_COMPLETION_TOKENS = "modelgate.completion_tokens"
ATTR_COST_MICROS = "modelgate.cost_micros"
ATTR_LATENCY_MS = "modelgate.latency_ms"
ATTR_TTFT_MS = "modelgate.ttft_ms"
ATTR_FALLBACKS = "modelgate.fallback_count"
ATTR_ATTEMPTS = "modelgate.attempt_count"
ATTR_PROMPT_HASH = "modelgate.prompt_hash"
ATTR_PROMPT_CHARS = "modelgate.prompt_chars"
ATTR_PROMPT_PREVIEW = "modelgate.prompt_preview"

_configured = False


def configure_tracing(settings: Settings) -> None:
    global _configured
    if _configured or not settings.otel_enabled:
        return
    provider = TracerProvider(
        resource=Resource.create({SERVICE_NAME: settings.otel_service_name})
    )
    if settings.otel_exporter_otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(
                    OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
                )
            )
        except Exception:  # pragma: no cover - exporter setup is environmental
            logger.exception("OTLP exporter setup failed; continuing without it")
    if settings.otel_console_export:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    _configured = True


def get_tracer(name: str = "modelgate") -> trace.Tracer:
    return trace.get_tracer(name)


def instrument_app(app, settings: Settings) -> None:
    if not settings.otel_enabled:
        return
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
    except Exception:  # pragma: no cover - instrumentation is environmental
        logger.exception("FastAPI instrumentation failed; continuing without it")
