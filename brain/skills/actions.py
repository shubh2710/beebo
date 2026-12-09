"""Actions that skills can run. A skill's `action:` names one of these handlers.

To add a new action: write a handler, register it in `build_builtin_actions()` (or in
your own module), then create a skill .md file whose `action:` uses the same id.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from shared.constants import ACTION_CAPTURE_IMAGE, ACTION_RUN_COMMAND
from shared.safety import validate_command

CAPTURE_IMAGE = ACTION_CAPTURE_IMAGE
RUN_COMMAND = ACTION_RUN_COMMAND


@dataclass(frozen=True)
class ActionContext:
    """What the running turn can do right now."""

    can_capture: bool
    can_run_command: bool = False


@dataclass(frozen=True)
class ActionResult:
    """What the model gets back. `requested_action` asks BODY to do something (e.g. a photo)."""

    result: str
    requested_action: str | None = None
    action_args: dict[str, Any] = field(default_factory=dict)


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


def _run_command(args: dict[str, Any], ctx: ActionContext) -> ActionResult:
    if not ctx.can_run_command:
        return ActionResult(result="Command execution is disabled on BODY right now.")
    command = str(args.get("command", "")).strip()
    allowed, reason = validate_command(command, safe_mode=True)
    if not allowed:
        return ActionResult(result=f"Command refused for safety: {reason}")
    return ActionResult(
        result=f"Running safe command on device: {command}",
        requested_action=RUN_COMMAND,
        action_args={"command": command},
    )


def build_builtin_actions() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(CAPTURE_IMAGE, _capture_image)
    registry.register(RUN_COMMAND, _run_command)
    return registry
