"""Robot state contract for GET /api/v1/robot/state."""

from pydantic import BaseModel, Field

from shared.schemas.reaction import Reaction
from shared.schemas.vision import Observation


class MoodSnapshot(BaseModel):
    """Mood levels between 0 (none) and 1 (full)."""

    energy: float = Field(ge=0, le=1)
    happiness: float = Field(ge=0, le=1)
    curiosity: float = Field(ge=0, le=1)


class RobotState(BaseModel):
    mood: MoodSnapshot
    last_reaction: Reaction | None = None
    last_observation: Observation | None = None
    looks: int = Field(ge=0)
