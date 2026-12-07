"""BODY's real BrainClient talking to the real BRAIN app in-process (Ollama is stubbed)."""

import numpy as np
from fastapi.testclient import TestClient

from body.camera.frames import encode_jpeg
from body.communication.brain_client import BrainClient, LookStatus
from brain.api.vision import get_vision_client
from brain.main import create_app
from shared.schemas.reaction import Expression
from shared.schemas.vision import Observation


class StubVision:
    async def analyze(self, image_bytes: bytes) -> Observation:
        return Observation(description="A person waves.", objects=["person"], scene="indoor")


def test_body_client_gets_reaction_from_brain() -> None:
    app = create_app()
    app.dependency_overrides[get_vision_client] = StubVision
    jpeg = encode_jpeg(np.zeros((480, 640, 3), dtype=np.uint8), max_width=512, quality=70)
    with TestClient(app, base_url="http://brain") as http:
        client = BrainClient("http://brain", timeout_seconds=5, http=http)
        assert client.health() is not None
        result = client.analyze(jpeg)
    assert result.status is LookStatus.OK
    assert result.reaction is not None
    assert result.reaction.expression == Expression.HAPPY
