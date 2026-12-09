"""BODY's BRAIN client against httpx.MockTransport (no server)."""

from collections.abc import Callable

import httpx

from body.communication.brain_client import BrainClient, LookStatus
from shared.schemas.reaction import Expression

_JPEG = b"\xff\xd8\xff\xd9"
_SUCCESS = {
    "success": True,
    "observation": {"description": "A desk.", "objects": ["desk"], "scene": "indoor"},
    "reaction": {"expression": "curious", "reason": "Something new: desk"},
    "processing_time_ms": 900,
    "error": None,
}


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> BrainClient:
    http = httpx.Client(base_url="http://brain", transport=httpx.MockTransport(handler))
    return BrainClient("http://brain", timeout_seconds=5, http=http)


def test_analyze_success_returns_reaction() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["has_image"] = _JPEG in request.content
        return httpx.Response(200, json=_SUCCESS)

    result = _client(handler).analyze(_JPEG)
    assert seen == {"path": "/api/v1/vision/analyze", "has_image": True}
    assert result.status is LookStatus.OK
    assert result.reaction is not None
    assert result.reaction.expression == Expression.CURIOUS
    assert result.observation is not None
    assert result.observation.description == "A desk."
    assert result.processing_time_ms == 900


def test_busy_brain() -> None:
    body = {"success": False, "processing_time_ms": 0, "error": "busy"}
    result = _client(lambda _r: httpx.Response(429, json=body)).analyze(_JPEG)
    assert result.status is LookStatus.BUSY


def test_brain_error_is_failed_with_message() -> None:
    body = {"success": False, "processing_time_ms": 3, "error": "Could not reach Ollama."}
    result = _client(lambda _r: httpx.Response(503, json=body)).analyze(_JPEG)
    assert result.status is LookStatus.FAILED
    assert result.error == "Could not reach Ollama."


def test_unreachable_brain_is_offline() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    client = _client(handler)
    assert client.analyze(_JPEG).status is LookStatus.OFFLINE
    assert client.health() is None


def test_timeout_is_failed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    assert _client(handler).analyze(_JPEG).status is LookStatus.FAILED


def test_garbage_response_is_failed() -> None:
    result = _client(lambda _r: httpx.Response(200, text="<html>")).analyze(_JPEG)
    assert result.status is LookStatus.FAILED


def test_health() -> None:
    body = {"status": "ok", "service": "beebo-brain", "version": "1.0.0"}
    health = _client(lambda _r: httpx.Response(200, json=body)).health()
    assert health is not None
    assert health.version == "1.0.0"

def test_chat_sends_allow_capture_and_returns_requested_action() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["sent_flag"] = b"allow_capture=false" in request.content
        body = {"success": True, "requested_action": "capture_image", "processing_time_ms": 4}
        return httpx.Response(200, json=body)

    result = _client(handler).chat("what are you looking at", allow_capture=False)
    assert seen == {"sent_flag": True}
    assert result.status is LookStatus.OK
    assert result.requested_action == "capture_image"
    assert result.reply is None
