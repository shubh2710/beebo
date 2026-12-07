"""Local Ollama client. Talks only to the configured host; there is no cloud fallback."""

from __future__ import annotations

import base64
import json
import logging

import httpx

from brain.vision.errors import ModelOutputError, OllamaTimeoutError, OllamaUnavailableError
from brain.vision.parsing import parse_model_content
from brain.vision.prompt import ANALYZE_PROMPT, KEEP_ALIVE, MAX_OUTPUT_TOKENS, OBSERVATION_FORMAT
from shared.schemas.vision import Observation

logger = logging.getLogger(__name__)

_ERROR_LIMIT = 300


class OllamaVisionClient:
    """POST /api/chat with one image and parse the structured observation."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float,
        num_ctx: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._num_ctx = num_ctx
        self._transport = transport

    async def analyze(self, image_bytes: bytes) -> Observation:
        options: dict[str, object] = {"temperature": 0.2, "num_predict": MAX_OUTPUT_TOKENS}
        if self._num_ctx is not None:
            options["num_ctx"] = self._num_ctx
        payload = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": ANALYZE_PROMPT,
                    "images": [base64.b64encode(image_bytes).decode("ascii")],
                }
            ],
            "stream": False,
            "format": OBSERVATION_FORMAT,
            "keep_alive": KEEP_ALIVE,
            "options": options,
        }
        timeout = httpx.Timeout(self._timeout_seconds)
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as http:
                response = await http.post(f"{self._base_url}/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama did not respond within {self._timeout_seconds:g} seconds."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                "Could not reach Ollama. Start it and check "
                "BEEBO_BRAIN_OLLAMA_HOST and BEEBO_BRAIN_OLLAMA_PORT."
            ) from exc

        if response.status_code != 200:
            raise OllamaUnavailableError(self._http_error(response))

        try:
            body = response.json()
            content = body["message"]["content"]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ModelOutputError("Ollama returned an unexpected response.") from exc
        logger.debug("model raw response: %s", content)
        return parse_model_content(content)

    def _http_error(self, response: httpx.Response) -> str:
        detail = _error_detail(response)
        if response.status_code == 404:
            return f"{detail} Pull the model with: ollama pull {self._model}"
        return detail


def _error_detail(response: httpx.Response) -> str:
    message: object
    try:
        payload = response.json()
        message = payload.get("error") if isinstance(payload, dict) else None
    except ValueError:
        message = None
    if not isinstance(message, str) or not message.strip():
        message = f"Ollama returned HTTP {response.status_code}."
    return message.strip()[:_ERROR_LIMIT]
