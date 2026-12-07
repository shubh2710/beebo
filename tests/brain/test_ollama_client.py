"""Ollama client tests. No server is started; httpx.MockTransport stands in for it."""

import asyncio
import base64
import json
from collections.abc import Callable

import httpx
import pytest

from brain.vision.client import OllamaVisionClient
from brain.vision.errors import ModelOutputError, OllamaTimeoutError, OllamaUnavailableError

_JPEG = b"\xff\xd8\xff\xd9"
_OBSERVATION = {
    "description": "A person is sitting nearby.",
    "objects": ["person", "chair"],
    "scene": "indoor",
}


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> OllamaVisionClient:
    return OllamaVisionClient(
        base_url="http://127.0.0.1:11434",
        model="gemma3:4b",
        timeout_seconds=5,
        transport=httpx.MockTransport(handler),
    )


def test_analyze_sends_image_and_parses_observation() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content.decode())
        content = json.dumps(_OBSERVATION)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    observation = asyncio.run(_client(handler).analyze(_JPEG))

    assert captured["path"] == "/api/chat"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "gemma3:4b"
    assert body["stream"] is False
    assert body["messages"][0]["images"] == [base64.b64encode(_JPEG).decode("ascii")]
    assert observation.description == "A person is sitting nearby."
    assert observation.objects == ["person", "chair"]
    assert observation.scene == "indoor"


def test_num_ctx_is_sent_when_configured() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content.decode()))
        return httpx.Response(200, json={"message": {"content": json.dumps(_OBSERVATION)}})

    client = OllamaVisionClient(
        base_url="http://127.0.0.1:11434",
        model="gemma3:4b",
        timeout_seconds=5,
        num_ctx=2048,
        transport=httpx.MockTransport(handler),
    )
    asyncio.run(client.analyze(_JPEG))
    assert captured["options"] == {"temperature": 0.2, "num_predict": 256, "num_ctx": 2048}


def test_analyze_trims_overlong_description() -> None:
    payload = {**_OBSERVATION, "description": "x" * 600, "objects": ["  lamp  ", "lamp", 3]}

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"message": {"content": json.dumps(payload)}}
        )

    observation = asyncio.run(_client(handler).analyze(_JPEG))
    assert len(observation.description) == 500
    assert observation.objects == ["lamp"]


def test_timeout_becomes_ollama_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(OllamaTimeoutError, match="5 seconds"):
        asyncio.run(_client(handler).analyze(_JPEG))


def test_connection_error_becomes_unavailable() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaUnavailableError, match="Could not reach Ollama"):
        asyncio.run(_client(handler).analyze(_JPEG))


def test_missing_model_mentions_pull() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'gemma3:4b' not found"})

    with pytest.raises(OllamaUnavailableError, match="ollama pull gemma3:4b"):
        asyncio.run(_client(handler).analyze(_JPEG))


def test_malformed_content_is_a_model_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "not json"}})

    with pytest.raises(ModelOutputError, match="not JSON"):
        asyncio.run(_client(handler).analyze(_JPEG))


def test_missing_scene_is_a_model_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        body = {"description": "Something.", "objects": []}
        return httpx.Response(200, json={"message": {"content": json.dumps(body)}})

    with pytest.raises(ModelOutputError, match="description or a scene"):
        asyncio.run(_client(handler).analyze(_JPEG))
