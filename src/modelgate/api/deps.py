"""FastAPI dependencies."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from modelgate.api.security import AuthError, Identity, extract_bearer
from modelgate.api.state import GatewayState
from modelgate.db.session import get_session
from modelgate.settings import Settings


def get_state(request: Request) -> GatewayState:
    state: GatewayState | None = getattr(request.app.state, "gateway", None)
    if state is None:  # pragma: no cover - only if lifespan did not run
        raise HTTPException(status_code=503, detail="gateway not initialised")
    return state


def get_app_settings(state: Annotated[GatewayState, Depends(get_state)]) -> Settings:
    return state.settings


SessionDep = Annotated[AsyncSession, Depends(get_session)]
StateDep = Annotated[GatewayState, Depends(get_state)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]


async def get_identity(
    state: StateDep,
    session: SessionDep,
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> Identity:
    try:
        token = extract_bearer(authorization, x_api_key)
        return await state.identities.resolve(session, token)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error": {
                    "message": exc.message,
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
        ) from exc


IdentityDep = Annotated[Identity, Depends(get_identity)]


async def require_admin(
    state: StateDep,
    x_admin_token: Annotated[str | None, Header()] = None,
) -> None:
    """Admin endpoints are closed unless MODELGATE_ADMIN_TOKEN is set and matches."""
    expected = state.settings.admin_token
    if not expected:
        raise HTTPException(
            status_code=403,
            detail="admin API disabled: set MODELGATE_ADMIN_TOKEN to enable it",
        )
    if not x_admin_token or x_admin_token != expected:
        raise HTTPException(status_code=401, detail="invalid admin token")


AdminDep = Annotated[None, Depends(require_admin)]
