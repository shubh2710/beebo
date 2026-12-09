"""Gemini client and tool registry tests. No network calls; a stub SDK client stands in."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types

from brain.vision.client import GeminiVisionClient
from brain.vision.errors import (
    ModelOutputError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from brain.vision.tools import ToolRegistry

_JPEG = b"\xff\xd8\xff\xd9"
_PNG = b"\x89PNG\r\n\x1a\n" + b"png"
_OBSERVATION = {
    "description": "A person is sitting nearby.",
    "objects": ["person", "chair"],
    "scene": "indoor",
}


class FakeModels:
    def __init__(self, result: Any = None, error: Exception | None = None, delay: float = 0.0):
        self._result = result
        self._error = error
        self._delay = delay
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return self._result


def _sdk(models: FakeModels) -> Any:
    return SimpleNamespace(aio=SimpleNamespace(models=models))


def test_analyze_sends_jpeg_and_parses_observation() -> None:
    models = FakeModels(result=SimpleNamespace(text=json.dumps(_OBSERVATION)))
    client = GeminiVisionClient(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        timeout_seconds=5,
        sdk_client=_sdk(models),
    )
    observation = asyncio.run(client.analyze(_JPEG))

    assert len(models.calls) == 1
    call = models.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    part = call["contents"][1]
    assert part.inline_data.mime_type == "image/jpeg"
    assert part.inline_data.data == _JPEG
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].tools is None
    assert observation.description == "A person is sitting nearby."
    assert observation.objects == ["person", "chair"]
    assert observation.scene == "indoor"


def test_analyze_detects_png_mime_type() -> None:
    models = FakeModels(result=SimpleNamespace(text=json.dumps(_OBSERVATION)))
    client = GeminiVisionClient(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        timeout_seconds=5,
        sdk_client=_sdk(models),
    )
    asyncio.run(client.analyze(_PNG))
    assert models.calls[0]["contents"][1].inline_data.mime_type == "image/png"


def test_registered_tools_are_passed_to_config() -> None:
    def wave_hand() -> str:
        """Wave BEEBO's hand."""
        return "waved"

    registry = ToolRegistry()
    registry.register(wave_hand)
    assert len(registry) == 1

    models = FakeModels(result=SimpleNamespace(text=json.dumps(_OBSERVATION)))
    client = GeminiVisionClient(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        timeout_seconds=5,
        tools=registry.list_tools(),
        sdk_client=_sdk(models),
    )
    asyncio.run(client.analyze(_JPEG))
    assert models.calls[0]["config"].tools == [wave_hand]


def test_missing_api_key_raises_unavailable() -> None:
    client = GeminiVisionClient(api_key="", model="gemini-3.5-flash-lite", timeout_seconds=5)
    with pytest.raises(ProviderUnavailableError, match="BEEBO_BRAIN_GEMINI_API_KEY"):
        asyncio.run(client.analyze(_JPEG))


def test_timeout_becomes_provider_timeout() -> None:
    models = FakeModels(result=SimpleNamespace(text=json.dumps(_OBSERVATION)), delay=0.2)
    client = GeminiVisionClient(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        timeout_seconds=0.05,
        sdk_client=_sdk(models),
    )
    with pytest.raises(ProviderTimeoutError, match="0.05 seconds"):
        asyncio.run(client.analyze(_JPEG))


def test_api_error_becomes_unavailable() -> None:
    err = genai_errors.APIError(403, {"error": {"message": "API key not valid"}})
    models = FakeModels(error=err)
    client = GeminiVisionClient(
        api_key="bad-key",
        model="gemini-3.5-flash-lite",
        timeout_seconds=5,
        sdk_client=_sdk(models),
    )
    with pytest.raises(ProviderUnavailableError, match="API key not valid"):
        asyncio.run(client.analyze(_JPEG))


def test_malformed_output_is_model_error() -> None:
    models = FakeModels(result=SimpleNamespace(text="not json"))
    client = GeminiVisionClient(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        timeout_seconds=5,
        sdk_client=_sdk(models),
    )
    with pytest.raises(ModelOutputError, match="not JSON"):
        asyncio.run(client.analyze(_JPEG))


class SequencedModels:
    """Returns the given responses one after another; records every request."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._responses.pop(0)


def _skill_set(tmp_path: Any) -> Any:
    from brain.skills.loader import load_skills

    return load_skills(tmp_path)


def test_chat_turn_plain_reply_without_skills(tmp_path: Any) -> None:
    models = SequencedModels([SimpleNamespace(text="Hello!", function_calls=None)])
    client = GeminiVisionClient(
        api_key="test-key", model="gemini-3.5-flash-lite", timeout_seconds=5,
        sdk_client=SimpleNamespace(aio=SimpleNamespace(models=models)),
    )
    turn = asyncio.run(
        client.chat_turn("hi", "", _skill_set(tmp_path), can_capture=True)
    )
    assert turn.reply == "Hello!"
    assert turn.requested_action is None
    assert not models.calls[0]["config"].tools


def test_chat_turn_model_calls_capture_skill(tmp_path: Any) -> None:
    (tmp_path / "capture_image.md").write_text(
        "---\nname: capture_image\n"
        "description: Take a photo when the user asks what BEEBO sees.\n"
        "action: capture_image\n---\n",
        encoding="utf-8",
    )
    call = SimpleNamespace(name="capture_image", args={})
    first = SimpleNamespace(
        text=None,
        function_calls=[call],
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
    )
    models = SequencedModels([first])
    client = GeminiVisionClient(
        api_key="test-key", model="gemini-3.5-flash-lite", timeout_seconds=5,
        sdk_client=SimpleNamespace(aio=SimpleNamespace(models=models)),
    )
    turn = asyncio.run(
        client.chat_turn("what are you looking at", "", _skill_set(tmp_path), can_capture=True)
    )
    assert turn.requested_action == "capture_image"
    assert turn.reply is None
    tools = models.calls[0]["config"].tools
    assert tools[0].function_declarations[0].name == "capture_image"


def test_llm_debug_flag_logs_request_and_response_at_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    models = FakeModels(result=SimpleNamespace(text=json.dumps(_OBSERVATION)))
    client = GeminiVisionClient(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        timeout_seconds=5,
        sdk_client=_sdk(models),
        llm_debug=True,
    )
    with caplog.at_level(logging.INFO):
        asyncio.run(client.analyze(_JPEG))
    assert "[LLM] --> request" in caplog.text
    assert "[LLM] <-- response" in caplog.text
