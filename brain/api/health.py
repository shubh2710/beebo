from fastapi import APIRouter

from shared.constants import APP_VERSION, SERVICE_BRAIN
from shared.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Liveness check used by BODY and by humans."""
    return HealthResponse(service=SERVICE_BRAIN, version=APP_VERSION)
