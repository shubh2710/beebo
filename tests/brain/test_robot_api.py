"""GET /api/v1/robot/state reflects what the analyze endpoint saw."""

from fastapi.testclient import TestClient

from brain.api.vision import get_vision_client
from brain.main import create_app
from shared.schemas.reaction import Expression
from shared.schemas.robot import RobotState
from shared.schemas.vision import Observation

_OBSERVATION = Observation(description="A cat on a sofa.", objects=["cat", "sofa"], scene="indoor")


class StubVision:
    async def analyze(self, image_bytes: bytes) -> Observation:
        return _OBSERVATION


def test_state_before_any_look() -> None:
    with TestClient(create_app()) as client:
        state = RobotState.model_validate(client.get("/api/v1/robot/state").json())
    assert state.looks == 0
    assert state.last_reaction is None
    assert state.last_observation is None
    assert 0 <= state.mood.energy <= 1


def test_state_after_a_look() -> None:
    app = create_app()
    app.dependency_overrides[get_vision_client] = StubVision
    with TestClient(app) as client:
        client.post(
            "/api/v1/vision/analyze",
            files={"image": ("frame.jpg", b"\xff\xd8\xff\xd9", "image/jpeg")},
        )
        state = RobotState.model_validate(client.get("/api/v1/robot/state").json())
    assert state.looks == 1
    assert state.last_observation == _OBSERVATION
    assert state.last_reaction is not None
    assert state.last_reaction.expression == Expression.HAPPY
