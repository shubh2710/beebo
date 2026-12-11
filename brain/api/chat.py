"""POST /api/v1/chat — text (+ optional photo or tool result) in, short spoken reply out.

Flow:
- Text only: LangGraph agent decides (via skills) whether it needs a photo or a safe device
  command. If it does, BRAIN returns `requested_action` (+ `action_args`) and BODY sends the
  result back.
- Text + photo: the model answers about that photo and returns a short description for memory.
- Text + tool_result: the model summarizes the device command output for the user.
"""

from __future__ import annotations

import inspect
import logging
import re
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from brain.api.vision import get_vision_client
from brain.config import get_settings
from brain.personality.memory import ConversationMemory
from brain.personality.personality import Personality
from brain.skills.loader import SkillSet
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

_FALLBACK_REPLY = "Hmm, I am not sure. Can you ask again?"
_EMOTION_TAG = re.compile(
    r"^\s*\[(happy|curious|surprised|sleepy|sad|neutral)\]\s*", re.IGNORECASE
)
_EMOJI_AND_MARKUP = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "\U0001F1E0-\U0001F1FF"
    r"*_`#~"
    "]+",
    flags=re.UNICODE,
)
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
    image: Annotated[UploadFile | None, File(description="Optional JPEG or PNG photo.")] = None,
    allow_capture: Annotated[
        bool, Form(description="False when BODY has no camera; BRAIN then never asks for a photo.")
    ] = True,
    allow_commands: Annotated[
        bool, Form(description="True when BODY allows safe Raspberry Pi / system commands.")
    ] = False,
    tool_result: Annotated[
        str | None, Form(description="Output returned by BODY after running a requested action.")
    ] = None,
) -> JSONResponse:
    """Chat with BEEBO. Uses the LangGraph agent to decide skills, photos, or safe Pi commands."""

    cleaned_text = text.strip()
    if not cleaned_text:
        return _failure(400, "Message text must not be blank.", 0)

    settings = get_settings()
    gate: InferenceGate = request.app.state.inference_gate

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
            if image_bytes is None:
                return await _answer_text(
                    request,
                    client,
                    cleaned_text,
                    allow_capture,
                    allow_commands,
                    tool_result,
                    started,
                )
            return await _answer_with_photo(request, client, cleaned_text, image_bytes, started)
        except VisionError as exc:
            elapsed = _elapsed_ms(started)
            logger.warning("chat failed: %s", exc.message)
            return _failure(_status_for(exc), exc.message, elapsed)
        except Exception:
            elapsed = _elapsed_ms(started)
            logger.exception("chat failed unexpectedly")
            return _failure(500, "Chat failed.", elapsed)
    finally:
        gate.release()


async def _answer_text(
    request: Request,
    client: VisionClient,
    user_text: str,
    allow_capture: bool,
    allow_commands: bool,
    tool_result: str | None,
    started: float,
) -> JSONResponse:
    memory: ConversationMemory = request.app.state.memory
    skills: SkillSet = request.app.state.skills
    vector_memory = getattr(request.app.state, "vector_memory", None)
    file_store = getattr(request.app.state, "file_store", None)

    context_parts = [memory.format_for_prompt()]
    if vector_memory is not None:
        relevant = vector_memory.search(user_text, top_k=4)
        if relevant:
            lines = [f"- [{m.category}] {m.text}" for m, _score in relevant]
            context_parts.append("Long-term memories:\n" + "\n".join(lines))
    if file_store is not None:
        file_note = file_store.summary_for_prompt()
        if file_note:
            context_parts.append(file_note)
    full_context = "\n\n".join(p for p in context_parts if p)

    turn_kwargs: dict[str, object] = {
        "user_text": user_text,
        "memory_context": full_context,
        "skills": skills,
        "can_capture": allow_capture,
        "can_run_command": allow_commands,
        "tool_result": tool_result,
    }
    params = inspect.signature(client.chat_turn).parameters
    if "vector_memory" in params:
        turn_kwargs["vector_memory"] = vector_memory
    if "file_store" in params:
        turn_kwargs["file_store"] = file_store

    turn = await client.chat_turn(**turn_kwargs)  # type: ignore[arg-type]
    elapsed = _elapsed_ms(started)
    if turn.requested_action:
        logger.info(
            "[AGENT] asked BODY for '%s' args=%s", turn.requested_action, turn.action_args
        )
        body = ChatResponse(
            success=True,
            requested_action=turn.requested_action,
            action_args=dict(turn.action_args),
            memory_saved=getattr(turn, "memory_saved", None),
            processing_time_ms=elapsed,
        )
        return JSONResponse(status_code=200, content=body.model_dump(mode="json"))

    raw_reply = (turn.reply or _FALLBACK_REPLY).strip()
    expression, reply = _parse_emotion_reply(raw_reply)
    reaction = Reaction(expression=expression, reason="Chatting interactively.")
    memory.record_exchange(user_text=user_text, beebo_reply=reply)
    await memory.compact_if_needed(summarizer=client.summarize)
    memory_saved = getattr(turn, "memory_saved", None)
    logger.info(
        "[CHAT] U=%r | B=%r | emotion=%s | memory_saved=%r | %d ms",
        user_text,
        reply,
        expression.value,
        memory_saved,
        elapsed,
    )

    body = ChatResponse(
        success=True,
        reply=reply,
        reaction=reaction,
        memory_saved=memory_saved,
        processing_time_ms=elapsed,
    )
    return JSONResponse(status_code=200, content=body.model_dump(mode="json"))


async def _answer_with_photo(
    request: Request,
    client: VisionClient,
    user_text: str,
    image_bytes: bytes,
    started: float,
) -> JSONResponse:
    settings = get_settings()
    personality: Personality = request.app.state.personality
    memory: ConversationMemory = request.app.state.memory
    skills: SkillSet = request.app.state.skills
    ai_log: AiResponseLog = request.app.state.ai_log

    output = await client.chat(
        user_text=user_text,
        memory_context=memory.format_for_prompt(),
        image_bytes=image_bytes,
        capabilities=skills.capabilities_summary(),
    )
    elapsed = _elapsed_ms(started)
    _parsed_expr, reply = _parse_emotion_reply(output.reply.strip())
    llm_expr = _to_expression(output.emotion)

    observation: Observation | None = None
    if output.description.strip():
        observation = Observation(
            description=output.description.strip(),
            objects=[o.strip() for o in output.objects if o.strip()],
            scene=output.scene.strip() or "unknown",
        )
        reaction = personality.react(observation)
        if llm_expr is not None:
            reaction = Reaction(expression=llm_expr, reason=reaction.reason)
        ai_log.record(settings.gemini_model, observation, reaction, elapsed)
    else:
        reaction = Reaction(
            expression=llm_expr or Expression.HAPPY, reason="Chatting with user."
        )

    memory.record_exchange(
        user_text=user_text,
        beebo_reply=reply,
        image_note=observation.description if observation else None,
    )
    await memory.compact_if_needed(summarizer=client.summarize)
    logger.info(
        "[SEE] photo | U=%r | B=%r | saw=%s | reaction=%s | %d ms",
        user_text,
        reply,
        observation.description if observation else "none",
        reaction.expression.value,
        elapsed,
    )

    body = ChatResponse(
        success=True,
        reply=reply,
        observation=observation,
        reaction=reaction,
        processing_time_ms=elapsed,
    )
    return JSONResponse(status_code=200, content=body.model_dump(mode="json"))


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


def _to_expression(name: str | None) -> Expression | None:
    if not name:
        return None
    try:
        return Expression(name.strip().lower())
    except ValueError:
        return None


def _parse_emotion_reply(raw: str) -> tuple[Expression, str]:
    """Extract leading [EMOTION] tag and strip emojis/markdown for clean TTS."""

    expression = Expression.HAPPY
    text = raw
    match = _EMOTION_TAG.match(text)
    if match:
        parsed = _to_expression(match.group(1))
        if parsed is not None:
            expression = parsed
        text = text[match.end() :]
    cleaned = " ".join(_EMOJI_AND_MARKUP.sub(" ", text).split()).strip()
    return expression, cleaned or _FALLBACK_REPLY
