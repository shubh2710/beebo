"""Actions that skills can run. A skill's `action:` names one of these handlers.

To add a new action: write a handler, register it in `build_builtin_actions()` (or in
your own module), then create a skill .md file whose `action:` uses the same id.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from shared.constants import ACTION_CAPTURE_IMAGE

CAPTURE_IMAGE = ACTION_CAPTURE_IMAGE


@dataclass(frozen=True)
class ActionContext:
    """What the running turn can do right now."""

    can_capture: bool


@dataclass(frozen=True)
class ActionResult:
    """What the model gets back. `requested_action` asks BODY to do something (e.g. a photo)."""

    result: str
    requested_action: str | None = None


ActionHandler = Callable[[dict[str, Any], ActionContext], ActionResult]


class ActionRegistry:
    def __init__(self) -> None:
        self._handlers: dict[str, ActionHandler] = {}

    def register(self, action_id: str, handler: ActionHandler) -> None:
        self._handlers[action_id] = handler

    def action_ids(self) -> list[str]:
        return sorted(self._handlers)

    def run(self, action_id: str, args: dict[str, Any], ctx: ActionContext) -> ActionResult:
        handler = self._handlers.get(action_id)
        if handler is None:
            return ActionResult(result=f"Unknown action: {action_id}.")
        return handler(args, ctx)


def _capture_image(_args: dict[str, Any], ctx: ActionContext) -> ActionResult:
    if not ctx.can_capture:
        return ActionResult(result="The camera is not available right now.")
    return ActionResult(result="A photo is being taken now.", requested_action=CAPTURE_IMAGE)


def build_builtin_actions() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(CAPTURE_IMAGE, _capture_image)
    return registry
