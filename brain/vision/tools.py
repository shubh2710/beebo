"""Tool registry seam for future Gemini function-calling tools.

Register plain Python functions (with type hints and docstrings) here; google-genai
automatically converts them into tool declarations and executes them when enabled.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

ToolCallable = Callable[..., Any]


class ToolRegistry:
    """Holds callables that Gemini can invoke during a turn."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolCallable] = {}

    def register(self, func: ToolCallable, name: str | None = None) -> ToolCallable:
        tool_name = name or func.__name__
        self._tools[tool_name] = func
        return func

    def list_tools(self) -> list[ToolCallable]:
        return list(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
