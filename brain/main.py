"""BEEBO BRAIN entry point. Run from the repository root: python -m brain.main"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, Response

from brain.api.chat import router as chat_router
from brain.api.files import router as files_router
from brain.api.health import router as health_router
from brain.api.memory import router as memory_router
from brain.api.robot import router as robot_router
from brain.api.vision import router as vision_router
from brain.config import get_settings
from brain.files.reader import ActiveFileStore
from brain.memory.vector_store import LightweightVectorMemory
from brain.personality.memory import ConversationMemory
from brain.personality.personality import Personality
from brain.skills.loader import load_skills
from brain.vision.ai_log import AiResponseLog
from brain.vision.gate import InferenceGate
from brain.vision.tools import ToolRegistry
from shared.constants import APP_VERSION, SERVICE_BRAIN
from shared.logging_config import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logger.info(
        "BEEBO BRAIN started",
        extra={
            "version": APP_VERSION,
            "gemini_model": settings.gemini_model,
            "log_level": settings.log_level,
            "llm_debug": settings.llm_debug,
        },
    )
    yield
    app.state.ai_log.close()
    app.state.vector_memory.close()
    logger.info("BEEBO BRAIN stopped")


def create_app() -> FastAPI:
    app = FastAPI(title="BEEBO BRAIN", version=APP_VERSION, lifespan=lifespan)

    @app.middleware("http")
    async def log_body_brain_http(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        started = time.perf_counter()
        client_host = request.client.host if request.client else "unknown"
        content_len = request.headers.get("content-length", "0")
        logger.debug(
            "[HTTP] --> %s %s from=%s content_type=%s bytes=%s",
            request.method,
            request.url.path,
            client_host,
            request.headers.get("content-type", "-"),
            content_len,
        )
        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.debug(
            "[HTTP] <-- %d %s %s (%d ms)",
            response.status_code,
            request.method,
            request.url.path,
            elapsed_ms,
        )
        return response

    settings = get_settings()
    vector_memory = LightweightVectorMemory(settings.memory_db_path)
    app.state.inference_gate = InferenceGate()
    app.state.personality = Personality()
    app.state.vector_memory = vector_memory
    app.state.memory = ConversationMemory(vector_store=vector_memory)
    app.state.file_store = ActiveFileStore()
    app.state.tool_registry = ToolRegistry()
    app.state.skills = load_skills(settings.skills_dir)
    app.state.ai_log = AiResponseLog(settings.ai_log_file)
    app.include_router(health_router)
    app.include_router(vision_router)
    app.include_router(chat_router)
    app.include_router(memory_router)
    app.include_router(files_router)
    app.include_router(robot_router)
    return app


app = create_app()


def main() -> None:
    settings = get_settings()
    setup_logging(SERVICE_BRAIN, settings.log_level, settings.log_json)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_config=None,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
