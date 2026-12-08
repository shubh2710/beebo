"""Gemini vision & chat client using google-genai. Structured for future tool calling."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from brain.personality.memory import ChatExchange
from brain.vision.errors import (
    ModelOutputError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from brain.vision.parsing import parse_model_content
from brain.vision.prompt import (
    ANALYZE_PROMPT,
    CHAT_SYSTEM_PROMPT,
    MAX_OUTPUT_TOKENS,
    MAX_SUMMARY_TOKENS,
    SUMMARY_PROMPT,
)
from brain.vision.tools import ToolCallable
from shared.schemas.vision import Observation

logger = logging.getLogger(__name__)

_PNG_PREFIX = b"\x89PNG\r\n\x1a\n"
_ERROR_LIMIT = 300


class ChatModelOutput(BaseModel):
    """Structured JSON returned by Gemini for a chat turn."""

    reply: str = Field(min_length=1, max_length=240)
    description: str = Field(default="", max_length=240)
    objects: list[str] = Field(default_factory=list, max_length=15)
    scene: str = Field(default="unknown", max_length=40)


class VisionClient(Protocol):
    async def analyze(self, image_bytes: bytes) -> Observation: ...

    async def chat(
        self,
        user_text: str,
        memory_context: str,
        image_bytes: bytes | None = None,
    ) -> ChatModelOutput: ...

    async def summarize(self, existing_summary: str, dropped: list[ChatExchange]) -> str: ...


class GeminiVisionClient:
    """Calls Gemini generate_content for vision analysis, chat, and compact memory summaries."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        tools: Sequence[ToolCallable] | None = None,
        sdk_client: Any | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._tools = list(tools) if tools else []
        self._sdk_client = sdk_client

    def _client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        if not self._api_key:
            raise ProviderUnavailableError(
                "BEEBO_BRAIN_GEMINI_API_KEY is not set. Add it to .env and restart BRAIN."
            )
        self._sdk_client = genai.Client(api_key=self._api_key)
        return self._sdk_client

    async def _generate(self, contents: list[Any], config: types.GenerateContentConfig) -> str:
        client = self._client()
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                ),
                timeout=self._timeout_seconds,
            )
        except TimeoutError as exc:
            raise ProviderTimeoutError(
                f"Gemini did not respond within {self._timeout_seconds:g} seconds."
            ) from exc
        except genai_errors.APIError as exc:
            detail = (exc.message or str(exc)).strip()[:_ERROR_LIMIT]
            raise ProviderUnavailableError(f"Gemini API error: {detail}") from exc
        except Exception as exc:
            if isinstance(exc, (ProviderUnavailableError, ProviderTimeoutError, ModelOutputError)):
                raise
            raise ProviderUnavailableError(
                "Could not reach Gemini API. Check network connectivity and "
                "BEEBO_BRAIN_GEMINI_API_KEY."
            ) from exc

        content = getattr(response, "text", None)
        logger.debug("model raw response: %s", content)
        if not isinstance(content, str) or not content.strip():
            raise ModelOutputError("Gemini returned an empty response.")
        return content

    async def analyze(self, image_bytes: bytes) -> Observation:
        mime_type = "image/png" if image_bytes.startswith(_PNG_PREFIX) else "image/jpeg"
        config_kwargs: dict[str, Any] = {
            "temperature": 0.3,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "response_mime_type": "application/json",
            "response_schema": Observation,
        }
        if self._tools:
            config_kwargs["tools"] = self._tools

        contents: list[Any] = [
            ANALYZE_PROMPT,
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ]
        raw = await self._generate(contents, types.GenerateContentConfig(**config_kwargs))
        return parse_model_content(raw)

    async def chat(
        self,
        user_text: str,
        memory_context: str,
        image_bytes: bytes | None = None,
    ) -> ChatModelOutput:
        config_kwargs: dict[str, Any] = {
            "temperature": 0.5,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "response_mime_type": "application/json",
            "response_schema": ChatModelOutput,
        }
        if self._tools:
            config_kwargs["tools"] = self._tools

        prompt_parts = [CHAT_SYSTEM_PROMPT]
        if memory_context:
            prompt_parts.append(memory_context)
        prompt_parts.append(f"User: {user_text.strip()}")

        contents: list[Any] = ["\n\n".join(prompt_parts)]
        if image_bytes:
            mime_type = "image/png" if image_bytes.startswith(_PNG_PREFIX) else "image/jpeg"
            contents.append(types.Part.from_bytes(data=image_bytes, mime_type=mime_type))

        raw = await self._generate(contents, types.GenerateContentConfig(**config_kwargs))
        try:
            payload = json.loads(raw)
            return ChatModelOutput.model_validate(payload)
        except Exception as exc:
            raise ModelOutputError("Gemini returned invalid chat JSON.") from exc

    async def summarize(self, existing_summary: str, dropped: list[ChatExchange]) -> str:
        lines = []
        for ex in dropped:
            seen = f" [saw: {ex.image_note}]" if ex.image_note else ""
            lines.append(f"U: {ex.user}{seen} | B: {ex.beebo}")
        prompt = f"{SUMMARY_PROMPT}\nOld memory: {existing_summary or 'none'}\nNew:\n" + "\n".join(
            lines
        )
        config = types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=MAX_SUMMARY_TOKENS,
        )
        return (await self._generate([prompt], config)).strip()
