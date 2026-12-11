"""Gemini client using google-genai: vision analysis, LangGraph chat with skills, and summaries."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from brain.agent.graph import BeeboAgent
from brain.personality.memory import ChatExchange
from brain.skills.actions import ActionContext
from brain.skills.loader import SkillSet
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
    TURN_SYSTEM_PROMPT,
    with_capabilities,
)
from brain.vision.tools import ToolCallable
from shared.schemas.vision import Observation

logger = logging.getLogger(__name__)

_PNG_PREFIX = b"\x89PNG\r\n\x1a\n"
_ERROR_LIMIT = 300
MAX_TOOL_STEPS = 4


class ChatModelOutput(BaseModel):
    """Structured JSON returned by Gemini for a chat turn that includes a photo."""

    reply: str = Field(min_length=1, max_length=240)
    emotion: str = Field(default="happy", max_length=20)
    description: str = Field(default="", max_length=240)
    objects: list[str] = Field(default_factory=list, max_length=15)
    scene: str = Field(default="unknown", max_length=40)


@dataclass(frozen=True)
class TurnResult:
    """Outcome of a text-only turn: a spoken reply, or a request for BODY to act first."""

    reply: str | None = None
    requested_action: str | None = None
    action_args: dict[str, Any] = field(default_factory=dict)
    memory_saved: str | None = None


class VisionClient(Protocol):
    async def analyze(self, image_bytes: bytes) -> Observation: ...

    async def chat(
        self,
        user_text: str,
        memory_context: str,
        image_bytes: bytes | None = None,
        capabilities: str = "",
    ) -> ChatModelOutput: ...

    async def chat_turn(
        self,
        user_text: str,
        memory_context: str,
        skills: SkillSet,
        can_capture: bool,
        can_run_command: bool = False,
        tool_result: str | None = None,
        vector_memory: Any = None,
        file_store: Any = None,
    ) -> TurnResult: ...

    async def summarize(self, existing_summary: str, dropped: list[ChatExchange]) -> str: ...


class GeminiVisionClient:
    """Calls Gemini generate_content for vision analysis, LangGraph agent chat, and summaries."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        tools: Sequence[ToolCallable] | None = None,
        sdk_client: Any | None = None,
        llm_debug: bool = False,
        max_steps: int = MAX_TOOL_STEPS,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._tools = list(tools) if tools else []
        self._sdk_client = sdk_client
        self._llm_debug = llm_debug
        self._agent = BeeboAgent(max_steps=max_steps)

    def _log_llm(self, message: str, *args: object) -> None:
        """Log LLM request/response at INFO when BEEBO_BRAIN_LLM_DEBUG=true, else at DEBUG."""

        if self._llm_debug:
            logger.info("[LLM] " + message, *args)
        else:
            logger.debug("[LLM] " + message, *args)

    def _client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        if not self._api_key:
            raise ProviderUnavailableError(
                "BEEBO_BRAIN_GEMINI_API_KEY is not set. Add it to .env and restart BRAIN."
            )
        self._sdk_client = genai.Client(api_key=self._api_key)
        return self._sdk_client

    async def _generate_response(
        self, contents: list[Any], config: types.GenerateContentConfig
    ) -> Any:
        client = self._client()
        started = time.perf_counter()
        self._log_llm(
            "--> request model=%s system=%r contents=%s tools=%s",
            self._model,
            _truncate(getattr(config, "system_instruction", None), 300),
            _summarize_contents(contents),
            _summarize_tools(getattr(config, "tools", None)),
        )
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
        except (ProviderUnavailableError, ProviderTimeoutError, ModelOutputError):
            raise
        except Exception as exc:
            raise ProviderUnavailableError(
                "Could not reach Gemini API. Check network connectivity and "
                "BEEBO_BRAIN_GEMINI_API_KEY."
            ) from exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        calls = [
            f"{c.name}({dict(c.args or {})})"
            for c in (getattr(response, "function_calls", None) or [])
        ]
        self._log_llm(
            "<-- response (%d ms) text=%r function_calls=%s",
            elapsed_ms,
            _truncate(getattr(response, "text", None), 500),
            calls,
        )
        return response

    async def _generate(self, contents: list[Any], config: types.GenerateContentConfig) -> str:
        response = await self._generate_response(contents, config)
        content = getattr(response, "text", None)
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
        capabilities: str = "",
    ) -> ChatModelOutput:
        """Chat about one photo. Returns the reply plus a short description of the photo."""

        config = types.GenerateContentConfig(
            temperature=0.5,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            response_mime_type="application/json",
            response_schema=ChatModelOutput,
        )
        prompt_parts = [with_capabilities(CHAT_SYSTEM_PROMPT, capabilities)]
        if memory_context:
            prompt_parts.append(memory_context)
        prompt_parts.append(f"User: {user_text.strip()}")

        contents: list[Any] = ["\n\n".join(prompt_parts)]
        if image_bytes:
            mime_type = "image/png" if image_bytes.startswith(_PNG_PREFIX) else "image/jpeg"
            contents.append(types.Part.from_bytes(data=image_bytes, mime_type=mime_type))

        raw = await self._generate(contents, config)
        try:
            return ChatModelOutput.model_validate(json.loads(raw))
        except Exception as exc:
            raise ModelOutputError("Gemini returned invalid chat JSON.") from exc

    async def chat_turn(
        self,
        user_text: str,
        memory_context: str,
        skills: SkillSet,
        can_capture: bool,
        can_run_command: bool = False,
        tool_result: str | None = None,
        vector_memory: Any = None,
        file_store: Any = None,
    ) -> TurnResult:
        """Text-only turn run through the LangGraph agent loop with all skills in memory."""

        ctx = ActionContext(
            can_capture=can_capture,
            can_run_command=can_run_command,
            vector_memory=vector_memory,
            file_store=file_store,
        )
        system_prompt = with_capabilities(TURN_SYSTEM_PROMPT, skills.capabilities_summary())
        declarations = [] if tool_result is not None else skills.declarations()

        config_kwargs: dict[str, Any] = {
            "temperature": 0.5,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "system_instruction": system_prompt,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if declarations:
            config_kwargs["tools"] = [
                types.Tool(
                    function_declarations=[
                        _to_function_declaration(item) for item in declarations
                    ]
                )
            ]
        config = types.GenerateContentConfig(**config_kwargs)

        prompt_parts = [part for part in (memory_context, f"User: {user_text.strip()}") if part]
        if tool_result is not None:
            prompt_parts.append(
                f"Device tool output:\n{tool_result}\n"
                "Answer the user briefly and cutely based on this output."
            )
        prompt = "\n\n".join(prompt_parts)

        final_state = await self._agent.run(
            prompt=prompt,
            invoke_model=self._generate_response,
            config=config,
            skills=skills,
            ctx=ctx,
        )
        return TurnResult(
            reply=final_state.get("reply"),
            requested_action=final_state.get("requested_action"),
            action_args=dict(final_state.get("action_args") or {}),
            memory_saved=ctx.saved_memories[-1] if ctx.saved_memories else None,
        )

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


def _to_function_declaration(item: dict[str, object]) -> types.FunctionDeclaration:
    kwargs: dict[str, Any] = {
        "name": str(item["name"]),
        "description": str(item["description"]),
    }
    if "parameters" in item:
        kwargs["parameters"] = item["parameters"]
    return types.FunctionDeclaration(**kwargs)


def _truncate(value: object, limit: int) -> str:
    if value is None:
        return ""
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "...(truncated)"


def _summarize_contents(contents: list[Any]) -> str:
    parts_summary: list[str] = []
    for item in contents:
        if isinstance(item, str):
            parts_summary.append(repr(_truncate(item, 300)))
        elif hasattr(item, "inline_data") and item.inline_data is not None:
            data = getattr(item.inline_data, "data", b"") or b""
            mime = getattr(item.inline_data, "mime_type", "image")
            parts_summary.append(f"<{mime} {len(data)} bytes>")
        elif hasattr(item, "parts") and item.parts is not None:
            role = getattr(item, "role", "?")
            texts = []
            for p in item.parts:
                if getattr(p, "text", None):
                    texts.append(_truncate(p.text, 250))
                elif getattr(p, "function_response", None):
                    fr = p.function_response
                    texts.append(f"fn_resp({fr.name}={fr.response})")
                elif getattr(p, "function_call", None):
                    fc = p.function_call
                    texts.append(f"fn_call({fc.name})")
            parts_summary.append(f"{role}:{texts}")
        else:
            parts_summary.append(type(item).__name__)
    return "[" + ", ".join(parts_summary) + "]"


def _summarize_tools(tools: Any) -> list[str]:
    if not tools:
        return []
    names: list[str] = []
    for tool in tools:
        decls = getattr(tool, "function_declarations", None)
        if decls:
            names.extend(str(d.name) for d in decls)
        elif callable(tool):
            names.append(getattr(tool, "__name__", "callable"))
    return names
