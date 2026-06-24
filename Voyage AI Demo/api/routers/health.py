"""Connectivity checks — confirms the API process is up and whether it can
reach MongoDB Atlas / has a Voyage API key configured."""
from fastapi import APIRouter

from api.schemas import HealthOut
from config import VOYAGE_API_KEY
from db.atlas_client import ping

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthOut,
    summary="Check API + MongoDB Atlas connectivity",
)
def health() -> HealthOut:
    try:
        mongo_ok = ping()
    except Exception:
        mongo_ok = False

    return HealthOut(
        status="ok" if mongo_ok else "degraded",
        mongodb_connected=mongo_ok,
        voyage_api_key_configured=bool(VOYAGE_API_KEY),
    )
