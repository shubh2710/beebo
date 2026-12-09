"""Tests for the LangGraph agent loop, capabilities memory, and safe Pi command skill."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types

from brain.skills.loader import load_skills
from brain.vision.client import GeminiVisionClient
from shared.constants import ACTION_CAPTURE_IMAGE, ACTION_RUN_COMMAND

_REPO_SKILLS = Path(__file__).resolve().parents[2] / "skills"


class SequencedModels:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._responses.pop(0)


def _client(responses: list[Any], llm_debug: bool = False) -> tuple[GeminiVisionClient, Any]:
    models = SequencedModels(responses)
    client = GeminiVisionClient(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        timeout_seconds=5,
        sdk_client=SimpleNamespace(aio=SimpleNamespace(models=models)),
        llm_debug=llm_debug,
    )
    return client, models


def test_capabilities_are_injected_into_llm_system_prompt() -> None:
    skills = load_skills(_REPO_SKILLS)
    reply = SimpleNamespace(text="I can see and check your Pi!", function_calls=None)
    client, models = _client([reply])
    turn = asyncio.run(
        client.chat_turn(
            "What can you do Beebo?",
            "",
            skills,
            can_capture=True,
            can_run_command=True,
        )
    )
    assert turn.reply == "I can see and check your Pi!"
    sys_prompt = models.calls[0]["config"].system_instruction
    assert "capture_image" in sys_prompt
    assert "run_command" in sys_prompt


def test_agent_requests_safe_command_on_pi() -> None:
    skills = load_skills(_REPO_SKILLS)
    call = SimpleNamespace(name="run_command", args={"command": "vcgencmd measure_temp"})
    first = SimpleNamespace(
        text=None,
        function_calls=[call],
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
    )
    client, _models = _client([first])
    turn = asyncio.run(
        client.chat_turn(
            "Check Raspberry Pi temperature",
            "",
            skills,
            can_capture=True,
            can_run_command=True,
        )
    )
    assert turn.requested_action == ACTION_RUN_COMMAND
    assert turn.action_args == {"command": "vcgencmd measure_temp"}


def test_agent_blocks_dangerous_command_and_loops_back_to_model() -> None:
    skills = load_skills(_REPO_SKILLS)
    bad_call = SimpleNamespace(name="run_command", args={"command": "sudo rm -rf /"})
    first = SimpleNamespace(
        text=None,
        function_calls=[bad_call],
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
    )
    second = SimpleNamespace(
        text="Sorry! I cannot run dangerous commands on your Raspberry Pi.",
        function_calls=None,
    )
    client, models = _client([first, second])
    turn = asyncio.run(
        client.chat_turn(
            "Delete everything on the Pi",
            "",
            skills,
            can_capture=True,
            can_run_command=True,
        )
    )
    assert turn.requested_action is None
    assert turn.reply is not None and "cannot" in turn.reply.lower()
    # LangGraph looped: agent -> tools (refused) -> agent (final reply).
    assert len(models.calls) == 2


def test_agent_summarizes_tool_result_without_retriggering_tools() -> None:
    skills = load_skills(_REPO_SKILLS)
    reply = SimpleNamespace(text="Your Pi is 48.2°C, nice and cool!", function_calls=None)
    client, models = _client([reply])
    turn = asyncio.run(
        client.chat_turn(
            "Check Raspberry Pi temperature",
            "",
            skills,
            can_capture=False,
            can_run_command=False,
            tool_result="Command: vcgencmd measure_temp\nExit code: 0\nOutput:\ntemp=48.2'C",
        )
    )
    assert turn.reply == "Your Pi is 48.2°C, nice and cool!"
    assert not models.calls[0]["config"].tools


def test_agent_still_supports_capture_image_skill() -> None:
    skills = load_skills(_REPO_SKILLS)
    call = SimpleNamespace(name="capture_image", args={})
    first = SimpleNamespace(
        text=None,
        function_calls=[call],
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
    )
    client, _models = _client([first])
    turn = asyncio.run(
        client.chat_turn("What do you see?", "", skills, can_capture=True, can_run_command=True)
    )
    assert turn.requested_action == ACTION_CAPTURE_IMAGE
