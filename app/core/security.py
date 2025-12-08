from fastapi import Header, HTTPException
from app.core.config import settings

async def verify_admin(x_admin_secret: str = Header(...)):
    """
    Dependency: Verifies the Admin Secret header.
    """
    if not settings.ADMIN_SECRET:
        raise HTTPException(status_code=500, detail="Server misconfiguration: Admin Secret not loaded.")
        
    if x_admin_secret != settings.ADMIN_SECRET:
        raise HTTPException(status_code=403, detail="Invalid Admin Secret")
    return True
