"""HTTP client for BRAIN. Blocking calls; used only from the look worker thread."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import httpx
from pydantic import ValidationError

from shared.constants import API_V1_PREFIX
from shared.schemas.chat import ChatResponse
from shared.schemas.health import HealthResponse
from shared.schemas.reaction import Reaction
from shared.schemas.vision import Observation, VisionAnalyzeResponse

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
    reaction: Reaction | None = None
    observation: Observation | None = None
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
        try:
            response = self._http.get("/health")
            response.raise_for_status()
            return HealthResponse.model_validate(response.json())
        except (httpx.HTTPError, ValueError, ValidationError):
            return None

    def analyze(self, jpeg: bytes) -> LookResult:
        try:
            response = self._http.post(
                f"{API_V1_PREFIX}/vision/analyze",
                files={"image": ("frame.jpg", jpeg, "image/jpeg")},
            )
        except httpx.TimeoutException:
            return LookResult(LookStatus.FAILED, error="BRAIN did not answer in time.")
        except httpx.HTTPError as exc:
            return LookResult(LookStatus.OFFLINE, error=f"Could not reach BRAIN: {exc}")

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

    def chat(self, text: str, jpeg: bytes | None = None, allow_capture: bool = True) -> ChatResult:
        files = {"image": ("frame.jpg", jpeg, "image/jpeg")} if jpeg else None
        data = {"text": text, "allow_capture": "true" if allow_capture else "false"}
        try:
            response = self._http.post(f"{API_V1_PREFIX}/chat", data=data, files=files)
        except httpx.TimeoutException:
            return ChatResult(LookStatus.FAILED, error="BRAIN did not answer in time.")
        except httpx.HTTPError as exc:
            return ChatResult(LookStatus.OFFLINE, error=f"Could not reach BRAIN: {exc}")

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
            reaction=body.reaction,
            observation=body.observation,
            processing_time_ms=body.processing_time_ms,
        )

    def close(self) -> None:
        self._http.close()
