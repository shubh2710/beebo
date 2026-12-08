"""API tests for image analysis. The vision client is replaced; Ollama is not called."""

import asyncio

import httpx
from fastapi.testclient import TestClient

from brain.api.vision import get_vision_client
from brain.config.settings import get_settings
from brain.main import create_app
from brain.vision.errors import (
    ModelOutputError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from shared.schemas.reaction import Expression
from shared.schemas.vision import Observation, VisionAnalyzeResponse

_JPEG = b"\xff\xd8\xff\xd9"
_PNG = b"\x89PNG\r\n\x1a\n" + b"png"
_OBSERVATION = Observation(
    description="A person is sitting nearby.",
    objects=["person", "chair"],
    scene="indoor",
)


class StubVision:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = 0
        self.last_image = b""

    async def analyze(self, image_bytes: bytes) -> Observation:
        self.calls += 1
        self.last_image = image_bytes
        if self.error is not None:
            raise self.error
        return _OBSERVATION


class HoldingVision:
    """Blocks inside analyze so a second request can arrive while the gate is held."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def analyze(self, image_bytes: bytes) -> Observation:
        self.calls += 1
        self.started.set()
        await self.release.wait()
        return _OBSERVATION


def _app(stub: StubVision | HoldingVision):
    app = create_app()
    app.dependency_overrides[get_vision_client] = lambda: stub
    return app


def _post(client: TestClient | httpx.AsyncClient, data: bytes, content_type: str = "image/jpeg"):
    return client.post(
        "/api/v1/vision/analyze",
        files={"image": ("frame.jpg", data, content_type)},
    )


def test_analyze_returns_observation_and_time() -> None:
    stub = StubVision()
    with TestClient(_app(stub)) as client:
        response = _post(client, _JPEG)
    body = response.json()
    assert response.status_code == 200
    parsed = VisionAnalyzeResponse.model_validate(body)
    assert parsed.success is True
    assert parsed.observation == _OBSERVATION
    assert parsed.error is None
    assert parsed.processing_time_ms >= 0
    assert parsed.reaction is not None
    assert parsed.reaction.expression == Expression.HAPPY
    assert stub.calls == 1
    assert stub.last_image == _JPEG


def test_png_is_accepted() -> None:
    stub = StubVision()
    with TestClient(_app(stub)) as client:
        response = _post(client, _PNG, "image/png")
    assert response.status_code == 200
    assert stub.last_image == _PNG


def test_non_image_is_rejected_before_inference() -> None:
    stub = StubVision()
    with TestClient(_app(stub)) as client:
        response = _post(client, b"hello", "text/plain")
    assert response.status_code == 400
    body = VisionAnalyzeResponse.model_validate(response.json())
    assert body.success is False
    assert body.error == "Image must be JPEG or PNG."
    assert stub.calls == 0


def test_empty_image_is_rejected() -> None:
    stub = StubVision()
    with TestClient(_app(stub)) as client:
        response = _post(client, b"")
    assert response.status_code == 400
    assert response.json()["error"] == "Image is empty."
    assert stub.calls == 0


def test_oversized_image_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("BEEBO_BRAIN_MAX_IMAGE_BYTES", "8")
    get_settings.cache_clear()
    stub = StubVision()
    try:
        with TestClient(_app(stub)) as client:
            response = _post(client, _JPEG + b"0123456789")
    finally:
        get_settings.cache_clear()
    assert response.status_code == 413
    assert response.json()["success"] is False
    assert stub.calls == 0


def test_timeout_is_504() -> None:
    stub = StubVision(error=ProviderTimeoutError("Gemini did not respond within 30 seconds."))
    with TestClient(_app(stub)) as client:
        response = _post(client, _JPEG)
    assert response.status_code == 504
    assert response.json()["success"] is False
    assert "30" in response.json()["error"]


def test_unreachable_provider_is_503() -> None:
    stub = StubVision(error=ProviderUnavailableError("Could not reach Gemini API."))
    with TestClient(_app(stub)) as client:
        response = _post(client, _JPEG)
    assert response.status_code == 503
    assert response.json()["error"] == "Could not reach Gemini API."


def test_bad_model_output_is_502() -> None:
    stub = StubVision(error=ModelOutputError("Ollama returned text that is not JSON."))
    with TestClient(_app(stub)) as client:
        response = _post(client, _JPEG)
    assert response.status_code == 502
    assert response.json()["observation"] is None
    assert response.json()["reaction"] is None


def test_unexpected_error_is_500_without_leaking_the_exception() -> None:
    stub = StubVision(error=RuntimeError("disk path /secret"))
    with TestClient(_app(stub)) as client:
        response = _post(client, _JPEG)
    assert response.status_code == 500
    assert response.json()["error"] == "Vision analysis failed."
    assert "secret" not in response.text


def test_overlapping_request_is_rejected() -> None:
    asyncio.run(_overlapping())


async def _overlapping() -> None:
    stub = HoldingVision()
    app = _app(stub)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://brain") as client:
        first = asyncio.create_task(_post(client, _JPEG))
        await asyncio.wait_for(stub.started.wait(), timeout=2)
        second = await _post(client, _JPEG)
        assert second.status_code == 429
        assert second.json()["error"] == "A vision request is already running."
        stub.release.set()
        first_response = await first
    assert first_response.status_code == 200
    assert stub.calls == 1
