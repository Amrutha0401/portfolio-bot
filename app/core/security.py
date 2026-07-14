"""FastAPI dependency enforcing the shared admin secret on protected routes."""

from __future__ import annotations

from fastapi import Depends, Header, HTTPException
from loguru import logger

from app.core.config import Settings, get_settings


async def verify_admin(
    x_admin_secret: str = Header(...),
    settings: Settings = Depends(get_settings),
) -> None:
    """Verify the `x-admin-secret` request header against the configured admin secret.

    Args:
        x_admin_secret: Value of the `x-admin-secret` request header.
        settings: Injected application settings.

    Raises:
        HTTPException: 500 if no admin secret is configured; 403 if the header doesn't match.
    """
    if not settings.admin_secret:
        logger.error("Admin secret is not configured; rejecting request")
        raise HTTPException(
            status_code=500, detail="Server misconfiguration: admin secret not loaded."
        )
    if x_admin_secret != settings.admin_secret:
        logger.warning("Rejected request with invalid admin secret")
        raise HTTPException(status_code=403, detail="Invalid admin secret")
