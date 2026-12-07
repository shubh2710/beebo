from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response of GET /health."""

    status: Literal["ok"] = "ok"
    service: str
    version: str
