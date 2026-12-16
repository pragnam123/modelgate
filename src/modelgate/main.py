"""FastAPI application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from modelgate.api import admin, v1_chat
from modelgate.api.state import build_state
from modelgate.db.redis_client import close_redis, init_redis
from modelgate.db.session import dispose_engine, init_engine, session_scope
from modelgate.settings import Settings, get_settings
from modelgate.telemetry.otel import configure_tracing, instrument_app

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_tracing(settings)
        init_engine(settings)
        redis = init_redis(settings)
        app.state.gateway = build_state(settings, redis)
        logger.info(
            "modelgate ready: %d providers, %d models, embedder=%s, semantic_cache=%s",
            len(app.state.gateway.registry.providers),
            len(app.state.gateway.registry.models),
            settings.embedder,
            settings.semantic_cache_enabled,
        )
        try:
            yield
        finally:
            await app.state.gateway.aclose()
            await close_redis()
            await dispose_engine()

    app = FastAPI(
        title="ModelGate",
        version="0.1.0",
        description=(
            "Self-hosted, OpenAI-compatible LLM gateway with routing, caching, "
            "budgets and an evaluation gate."
        ),
        lifespan=lifespan,
    )

    app.include_router(v1_chat.router, prefix="/v1", tags=["openai"])
    app.include_router(admin.router, prefix="/admin", tags=["admin"])

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard() -> FileResponse:
        index = STATIC_DIR / "dashboard.html"
        if not index.exists():  # pragma: no cover
            raise HTTPException(status_code=404, detail="dashboard not installed")
        return FileResponse(index)

    @app.get("/healthz", tags=["ops"])
    async def healthz() -> dict[str, str]:
        """Liveness: the process is up. Deliberately touches no dependency."""
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"])
    async def readyz(request: Request) -> JSONResponse:
        """Readiness: Postgres and Redis both answer."""
        checks: dict[str, str] = {}
        ok = True
        try:
            async with session_scope() as session:
                await session.execute(text("SELECT 1"))
            checks["postgres"] = "ok"
        except Exception as exc:
            checks["postgres"] = f"error: {type(exc).__name__}"
            ok = False
        try:
            await request.app.state.gateway.redis.ping()
            checks["redis"] = "ok"
        except Exception as exc:
            checks["redis"] = f"error: {type(exc).__name__}"
            ok = False
        return JSONResponse(
            status_code=200 if ok else 503,
            content={"status": "ready" if ok else "not_ready", "checks": checks},
        )

    # -- consistent OpenAI-shaped errors ---------------------------------
    @app.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, dict) and "error" in detail:
            body = detail
        else:
            body = {
                "error": {
                    "message": detail if isinstance(detail, str) else str(detail),
                    "type": "invalid_request_error" if exc.status_code < 500 else "server_error",
                    "code": None,
                }
            }
        return JSONResponse(status_code=exc.status_code, content=body, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": "request validation failed",
                    "type": "invalid_request_error",
                    "code": "validation_error",
                    "detail": exc.errors(),
                }
            },
        )

    instrument_app(app, settings)
    return app


# Module-level instance for `uvicorn modelgate.main:app`.
# Use `--factory modelgate.main:create_app` if you need per-worker settings.
app = create_app()
