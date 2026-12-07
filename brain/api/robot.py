"""GET /api/v1/robot/state — current mood and the last thing BEEBO saw."""

from fastapi import APIRouter, Request

from brain.personality.personality import Personality
from shared.constants import API_V1_PREFIX
from shared.schemas.robot import RobotState

router = APIRouter(prefix=API_V1_PREFIX, tags=["robot"])


@router.get("/robot/state", response_model=RobotState)
async def robot_state(request: Request) -> RobotState:
    personality: Personality = request.app.state.personality
    return personality.state()
