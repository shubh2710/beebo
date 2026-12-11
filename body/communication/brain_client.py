"""HTTP client for BRAIN. Blocking calls; used only from background worker threads."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from shared.constants import API_V1_PREFIX
from shared.schemas.chat import ChatResponse
from shared.schemas.health import HealthResponse
from shared.schemas.reaction import Reaction
from shared.schemas.vision import Observation, VisionAnalyzeResponse

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT_SECONDS = 5.0


class LookStatus(StrEnum):
    OK = "ok"
    # BRAIN is still working on an earlier image.
    BUSY = "busy"
    # BRAIN could not be reached at all.
    OFFLINE = "offline"
    # BRAIN answered but could not analyze (Gemini down, timeout, bad output).
    FAILED = "failed"


@dataclass(frozen=True)
class LookResult:
    status: LookStatus
    reaction: Reaction | None = None
    error: str | None = None
    processing_time_ms: int = 0
    observation: Observation | None = None


@dataclass(frozen=True)
class ChatResult:
    status: LookStatus
    reply: str | None = None
    requested_action: str | None = None
    action_args: dict[str, Any] = field(default_factory=dict)
    reaction: Reaction | None = None
    observation: Observation | None = None
    memory_saved: str | None = None
    error: str | None = None
    processing_time_ms: int = 0


class BrainClient:
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float,
        http: httpx.Client | None = None,
    ) -> None:
        connect = min(_CONNECT_TIMEOUT_SECONDS, timeout_seconds)
        timeout = httpx.Timeout(timeout_seconds, connect=connect)
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout)

    def health(self) -> HealthResponse | None:
        started = time.perf_counter()
        logger.debug("[HTTP] --> GET /health")
        try:
            response = self._http.get("/health")
            response.raise_for_status()
            parsed = HealthResponse.model_validate(response.json())
            logger.debug(
                "[HTTP] <-- %d GET /health (%d ms) service=%s version=%s",
                response.status_code,
                _elapsed_ms(started),
                parsed.service,
                parsed.version,
            )
            return parsed
        except (httpx.HTTPError, ValueError, ValidationError) as exc:
            logger.debug("[HTTP] <-- GET /health failed (%d ms): %s", _elapsed_ms(started), exc)
            return None

    def analyze(self, jpeg: bytes) -> LookResult:
        started = time.perf_counter()
        logger.debug("[HTTP] --> POST %s/vision/analyze image_bytes=%d", API_V1_PREFIX, len(jpeg))
        try:
            response = self._http.post(
                f"{API_V1_PREFIX}/vision/analyze",
                files={"image": ("frame.jpg", jpeg, "image/jpeg")},
            )
        except httpx.TimeoutException:
            logger.debug(
                "[HTTP] <-- POST %s/vision/analyze timeout (%d ms)",
                API_V1_PREFIX,
                _elapsed_ms(started),
            )
            return LookResult(LookStatus.FAILED, error="BRAIN did not answer in time.")
        except httpx.HTTPError as exc:
            logger.debug(
                "[HTTP] <-- POST %s/vision/analyze offline (%d ms): %s",
                API_V1_PREFIX,
                _elapsed_ms(started),
                exc,
            )
            return LookResult(LookStatus.OFFLINE, error=f"Could not reach BRAIN: {exc}")

        logger.debug(
            "[HTTP] <-- %d POST %s/vision/analyze (%d ms) body=%s",
            response.status_code,
            API_V1_PREFIX,
            _elapsed_ms(started),
            response.text[:300],
        )
        if response.status_code == 429:
            return LookResult(LookStatus.BUSY, error="BRAIN is busy.")
        try:
            body = VisionAnalyzeResponse.model_validate(response.json())
        except (ValueError, ValidationError):
            return LookResult(
                LookStatus.FAILED, error=f"BRAIN returned HTTP {response.status_code}."
            )
        if not body.success or body.reaction is None:
            return LookResult(
                LookStatus.FAILED,
                error=body.error or f"BRAIN returned HTTP {response.status_code}.",
                processing_time_ms=body.processing_time_ms,
            )
        return LookResult(
            LookStatus.OK,
            reaction=body.reaction,
            processing_time_ms=body.processing_time_ms,
            observation=body.observation,
        )

    def chat(
        self,
        text: str,
        jpeg: bytes | None = None,
        allow_capture: bool = True,
        allow_commands: bool = False,
        tool_result: str | None = None,
    ) -> ChatResult:
        started = time.perf_counter()
        files = {"image": ("frame.jpg", jpeg, "image/jpeg")} if jpeg else None
        data: dict[str, str] = {
            "text": text,
            "allow_capture": "true" if allow_capture else "false",
            "allow_commands": "true" if allow_commands else "false",
        }
        if tool_result is not None:
            data["tool_result"] = tool_result

        logger.debug(
            "[HTTP] --> POST %s/chat text=%r image_bytes=%d allow_capture=%s "
            "allow_commands=%s has_tool_result=%s",
            API_V1_PREFIX,
            text[:120],
            len(jpeg) if jpeg else 0,
            allow_capture,
            allow_commands,
            tool_result is not None,
        )
        try:
            response = self._http.post(f"{API_V1_PREFIX}/chat", data=data, files=files)
        except httpx.TimeoutException:
            logger.debug(
                "[HTTP] <-- POST %s/chat timeout (%d ms)", API_V1_PREFIX, _elapsed_ms(started)
            )
            return ChatResult(LookStatus.FAILED, error="BRAIN did not answer in time.")
        except httpx.HTTPError as exc:
            logger.debug(
                "[HTTP] <-- POST %s/chat offline (%d ms): %s",
                API_V1_PREFIX,
                _elapsed_ms(started),
                exc,
            )
            return ChatResult(LookStatus.OFFLINE, error=f"Could not reach BRAIN: {exc}")

        logger.debug(
            "[HTTP] <-- %d POST %s/chat (%d ms) body=%s",
            response.status_code,
            API_V1_PREFIX,
            _elapsed_ms(started),
            response.text[:400],
        )
        if response.status_code == 429:
            return ChatResult(LookStatus.BUSY, error="BRAIN is busy.")
        try:
            body = ChatResponse.model_validate(response.json())
        except (ValueError, ValidationError):
            return ChatResult(
                LookStatus.FAILED, error=f"BRAIN returned HTTP {response.status_code}."
            )
        if not body.success:
            return ChatResult(
                LookStatus.FAILED,
                error=body.error or f"BRAIN returned HTTP {response.status_code}.",
                processing_time_ms=body.processing_time_ms,
            )
        return ChatResult(
            LookStatus.OK,
            reply=body.reply,
            requested_action=body.requested_action,
            action_args=dict(body.action_args),
            reaction=body.reaction,
            observation=body.observation,
            memory_saved=body.memory_saved,
            processing_time_ms=body.processing_time_ms,
        )

    def list_memories(self) -> dict[str, Any] | None:
        try:
            resp = self._http.get(f"{API_V1_PREFIX}/memory")
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else None
        except (httpx.HTTPError, ValueError):
            return None

    def delete_memory(self, memory_id: int) -> bool:
        try:
            resp = self._http.delete(f"{API_V1_PREFIX}/memory/{memory_id}")
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_files(self) -> list[dict[str, Any]]:
        try:
            resp = self._http.get(f"{API_V1_PREFIX}/files")
            resp.raise_for_status()
            data = resp.json()
            files = data.get("files", []) if isinstance(data, dict) else []
            return files if isinstance(files, list) else []
        except (httpx.HTTPError, ValueError):
            return []

    def upload_file(self, path: Path) -> dict[str, Any] | None:
        try:
            raw = path.read_bytes()
            resp = self._http.post(
                f"{API_V1_PREFIX}/files/upload",
                files={"file": (path.name, raw, "application/octet-stream")},
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else None
        except (OSError, httpx.HTTPError, ValueError) as exc:
            logger.warning("[FILE] upload failed for %s: %s", path.name, exc)
            return None

    def delete_file(self, file_id: str) -> bool:
        try:
            resp = self._http.delete(f"{API_V1_PREFIX}/files/{file_id}")
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def close(self) -> None:
        self._http.close()


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
