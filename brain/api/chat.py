"""POST /api/v1/chat — user speech/text + optional camera frame -> short reply + memory."""

from __future__ import annotations

import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from brain.api.vision import get_vision_client
from brain.config import get_settings
from brain.personality.memory import ConversationMemory
from brain.personality.personality import Personality
from brain.vision.ai_log import AiResponseLog
from brain.vision.client import VisionClient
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
from shared.schemas.chat import ChatResponse
from shared.schemas.reaction import Expression, Reaction
from shared.schemas.vision import Observation

logger = logging.getLogger(__name__)

router = APIRouter(prefix=API_V1_PREFIX, tags=["chat"])

_ERROR_STATUS: dict[type[VisionError], int] = {
    ProviderTimeoutError: 504,
    ProviderUnavailableError: 503,
    ModelOutputError: 502,
}


@router.post("/chat", response_model=ChatResponse)
async def chat_with_beebo(
    request: Request,
    text: Annotated[str, Form(min_length=1, max_length=500)],
    client: Annotated[VisionClient, Depends(get_vision_client)],
    image: Annotated[UploadFile | None, File(description="Optional JPEG or PNG frame.")] = None,
) -> JSONResponse:
    """Chat with BEEBO using optional camera view and rolling 10-turn + summary memory."""

    cleaned_text = text.strip()
    if not cleaned_text:
        return _failure(400, "Message text must not be blank.", 0)

    settings = get_settings()
    gate: InferenceGate = request.app.state.inference_gate
    personality: Personality = request.app.state.personality
    memory: ConversationMemory = request.app.state.memory
    ai_log: AiResponseLog = request.app.state.ai_log

    image_bytes: bytes | None = None
    if image is not None:
        try:
            image_bytes = await read_image(image, settings.max_image_bytes)
        except ImageRejectedError as exc:
            return _failure(exc.status_code, exc.message, 0)

    if not await gate.try_acquire():
        return _failure(429, "BEEBO is busy thinking.", 0)

    started = time.perf_counter()
    try:
        try:
            output = await client.chat(
                user_text=cleaned_text,
                memory_context=memory.format_for_prompt(),
                image_bytes=image_bytes,
            )
        except VisionError as exc:
            elapsed = _elapsed_ms(started)
            logger.warning("chat failed: %s", exc.message)
            return _failure(_status_for(exc), exc.message, elapsed)
        except Exception:
            elapsed = _elapsed_ms(started)
            logger.exception("chat failed unexpectedly")
            return _failure(500, "Chat failed.", elapsed)

        elapsed = _elapsed_ms(started)
        observation: Observation | None = None
        if output.description.strip():
            observation = Observation(
                description=output.description.strip(),
                objects=[o.strip() for o in output.objects if o.strip()],
                scene=output.scene.strip() or "unknown",
            )
            reaction = personality.react(observation)
        else:
            reaction = Reaction(expression=Expression.HAPPY, reason="Chatting with user.")

        memory.record_exchange(
            user_text=cleaned_text,
            beebo_reply=output.reply.strip(),
            image_note=observation.description if observation else None,
        )
        await memory.compact_if_needed(summarizer=client.summarize)

        logger.info(
            "AI chat: U=%r | B=%r | saw=%s | reaction=%s | %d ms",
            cleaned_text,
            output.reply.strip(),
            observation.description if observation else "none",
            reaction.expression.value,
            elapsed,
        )
        if observation is not None:
            ai_log.record(settings.gemini_model, observation, reaction, elapsed)

        body = ChatResponse(
            success=True,
            reply=output.reply.strip(),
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
    body = ChatResponse(success=False, processing_time_ms=processing_time_ms, error=message)
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
