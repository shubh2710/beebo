"""Gemini vision client using google-genai. Structured for future tool calling."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from brain.vision.errors import (
    ModelOutputError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from brain.vision.parsing import parse_model_content
from brain.vision.prompt import ANALYZE_PROMPT, MAX_OUTPUT_TOKENS
from brain.vision.tools import ToolCallable
from shared.schemas.vision import Observation

logger = logging.getLogger(__name__)

_PNG_PREFIX = b"\x89PNG\r\n\x1a\n"
_ERROR_LIMIT = 300


class VisionClient(Protocol):
    async def analyze(self, image_bytes: bytes) -> Observation: ...


class GeminiVisionClient:
    """Calls Gemini generate_content with one image and parses the structured Observation."""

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

    async def analyze(self, image_bytes: bytes) -> Observation:
        client = self._client()
        mime_type = "image/png" if image_bytes.startswith(_PNG_PREFIX) else "image/jpeg"
        config_kwargs: dict[str, Any] = {
            "temperature": 0.2,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "response_mime_type": "application/json",
            "response_schema": Observation,
        }
        if self._tools:
            config_kwargs["tools"] = self._tools

        config = types.GenerateContentConfig(**config_kwargs)
        contents = [
            ANALYZE_PROMPT,
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ]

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
        return parse_model_content(content)
