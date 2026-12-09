"""POST /api/v1/vision/analyze — one local image in, one observation and reaction out."""

from __future__ import annotations

import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.responses import JSONResponse

from brain.config import get_settings
from brain.personality.personality import Personality
from brain.vision.ai_log import AiResponseLog
from brain.vision.client import GeminiVisionClient, VisionClient
from brain.vision.errors import (
    ImageRejectedError,
    ModelOutputError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    VisionError,
)
from brain.vision.gate import InferenceGate
from brain.vision.images import read_image
from shared.constants import API_V1_PREFIX
from shared.schemas.vision import VisionAnalyzeResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix=API_V1_PREFIX, tags=["vision"])

_ERROR_STATUS: dict[type[VisionError], int] = {
    ProviderTimeoutError: 504,
    ProviderUnavailableError: 503,
    ModelOutputError: 502,
}


def get_vision_client(request: Request) -> VisionClient:
    settings = get_settings()
    tools = request.app.state.tool_registry.list_tools()
    return GeminiVisionClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        tools=tools,
        llm_debug=settings.llm_debug,
        max_steps=settings.agent_max_steps,
    )


@router.post(
    "/vision/analyze",
    response_model=VisionAnalyzeResponse,
    responses={
        400: {"model": VisionAnalyzeResponse},
        413: {"model": VisionAnalyzeResponse},
        429: {"model": VisionAnalyzeResponse},
        500: {"model": VisionAnalyzeResponse},
        502: {"model": VisionAnalyzeResponse},
        503: {"model": VisionAnalyzeResponse},
        504: {"model": VisionAnalyzeResponse},
    },
)
async def analyze_image(
    request: Request,
    image: Annotated[UploadFile, File(description="One JPEG or PNG frame.")],
    client: Annotated[VisionClient, Depends(get_vision_client)],
) -> JSONResponse:
    """Analyze one image with the Gemini vision model. Only one call runs at a time."""

    settings = get_settings()
    gate: InferenceGate = request.app.state.inference_gate
    personality: Personality = request.app.state.personality
    ai_log: AiResponseLog = request.app.state.ai_log
    try:
        image_bytes = await read_image(image, settings.max_image_bytes)
    except ImageRejectedError as exc:
        return _failure(exc.status_code, exc.message, 0)

    if not await gate.try_acquire():
        logger.info("vision request rejected because inference is already running")
        return _failure(429, "A vision request is already running.", 0)

    started = time.perf_counter()
    try:
        try:
            observation = await client.analyze(image_bytes)
        except VisionError as exc:
            elapsed = _elapsed_ms(started)
            logger.warning(
                "vision analysis failed",
                extra={"error": exc.message, "processing_time_ms": elapsed},
            )
            return _failure(_status_for(exc), exc.message, elapsed)
        except Exception:
            elapsed = _elapsed_ms(started)
            logger.exception("vision analysis failed unexpectedly")
            return _failure(500, "Vision analysis failed.", elapsed)

        elapsed = _elapsed_ms(started)
        reaction = personality.react(observation)
        request.app.state.memory.record_vision_note(observation.description)
        logger.info(
            "AI response: %s | objects: %s | scene: %s | reaction: %s (%s) | %d ms",
            observation.description,
            ", ".join(observation.objects) or "none",
            observation.scene,
            reaction.expression.value,
            reaction.reason,
            elapsed,
            extra={
                "processing_time_ms": elapsed,
                "scene": observation.scene,
                "object_count": len(observation.objects),
                "expression": reaction.expression.value,
            },
        )
        ai_log.record(settings.gemini_model, observation, reaction, elapsed)
        body = VisionAnalyzeResponse(
            success=True,
            observation=observation,
            reaction=reaction,
            processing_time_ms=elapsed,
        )
        return JSONResponse(status_code=200, content=body.model_dump(mode="json"))
    finally:
        gate.release()


def _status_for(exc: VisionError) -> int:
    for error_type, status in _ERROR_STATUS.items():
        if isinstance(exc, error_type):
            return status
    return 500


def _failure(status_code: int, message: str, processing_time_ms: int) -> JSONResponse:
    body = VisionAnalyzeResponse(
        success=False,
        processing_time_ms=processing_time_ms,
        error=message,
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
