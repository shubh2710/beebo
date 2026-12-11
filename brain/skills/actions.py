"""Actions that skills can run. A skill's `action:` names one of these handlers.

Local BRAIN actions (memory, file reading) run right inside the LangGraph loop.
BODY hardware actions (camera, commands, motors, ultrasonic, sensors, camera mount)
return `requested_action` + `action_args` so BODY executes them on the robot.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from shared.constants import (
    ACTION_CAPTURE_IMAGE,
    ACTION_MOVE_CAMERA,
    ACTION_MOVE_ROBOT,
    ACTION_READ_SENSORS,
    ACTION_RUN_COMMAND,
    ACTION_SCAN_OBSTACLES,
)
from shared.safety import validate_command

if TYPE_CHECKING:
    from brain.files.reader import ActiveFileStore
    from brain.memory.vector_store import LightweightVectorMemory

CAPTURE_IMAGE = ACTION_CAPTURE_IMAGE
RUN_COMMAND = ACTION_RUN_COMMAND
REMEMBER_MEMORY = "remember_memory"
RECALL_MEMORY = "recall_memory"
READ_FILE = "read_file"
MOVE_ROBOT = ACTION_MOVE_ROBOT
SCAN_OBSTACLES = ACTION_SCAN_OBSTACLES
READ_SENSORS = ACTION_READ_SENSORS
MOVE_CAMERA = ACTION_MOVE_CAMERA

_VALID_DIRECTIONS = {"forward", "backward", "left", "right", "stop"}


@dataclass
class ActionContext:
    """What the running turn can do right now."""

    can_capture: bool
    can_run_command: bool = False
    can_hardware: bool = True
    vector_memory: LightweightVectorMemory | None = None
    file_store: ActiveFileStore | None = None
    saved_memories: list[str] = field(default_factory=list)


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


def _remember_memory(args: dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.vector_memory is None:
        return ActionResult(result="Long-term memory store is not enabled.")
    fact = str(args.get("fact", "")).strip()
    category = str(args.get("category", "general")).strip() or "general"
    if not fact:
        return ActionResult(result="No fact provided to remember.")
    item, created = ctx.vector_memory.add(fact, category=category)
    ctx.saved_memories.append(item.text)
    verb = "Saved new" if created else "Updated existing"
    return ActionResult(
        result=(
            f"{verb} memory (id={item.id}, category={item.category}): {item.text}. "
            "Always confirm clearly to the user that you saved this to memory."
        )
    )


def _recall_memory(args: dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.vector_memory is None:
        return ActionResult(result="Long-term memory store is not enabled.")
    query = str(args.get("query", "")).strip()
    if not query:
        items = ctx.vector_memory.list_all(limit=8)
        if not items:
            return ActionResult(result="No long-term memories are saved yet.")
        lines = [f"- [{m.category}] {m.text}" for m in items]
        return ActionResult(result="Saved memories:\n" + "\n".join(lines))
    matches = ctx.vector_memory.search(query, top_k=5)
    if not matches:
        return ActionResult(result=f"No saved memories matched '{query}'.")
    lines = [f"- [{m.category}] {m.text} (score={score:.2f})" for m, score in matches]
    return ActionResult(result="Relevant memories:\n" + "\n".join(lines))


def _read_file(args: dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.file_store is None:
        return ActionResult(result="File reading is not available right now.")
    filename = str(args.get("filename", "")).strip()
    query = str(args.get("query", "")).strip()
    excerpt = ctx.file_store.read_excerpt(filename=filename, query=query)
    return ActionResult(
        result=(
            f"{excerpt}\n\n"
            "(Use this only for the current answer. Do NOT save file contents to long-term memory.)"
        )
    )


def _move_robot(args: dict[str, Any], ctx: ActionContext) -> ActionResult:
    if not ctx.can_hardware:
        return ActionResult(result="Robot drive motors are disabled right now.")
    direction = str(args.get("direction", "stop")).strip().lower()
    if direction not in _VALID_DIRECTIONS:
        return ActionResult(
            result=f"Invalid direction '{direction}'. Use forward, backward, left, right, or stop."
        )
    speed = _clamp_int(args.get("speed", 65), 20, 100, default=65)
    duration_s = _clamp_float(args.get("duration_s", 1.0), 0.2, 5.0, default=1.0)
    return ActionResult(
        result=f"Moving robot {direction} at {speed}% for {duration_s:.1f}s.",
        requested_action=MOVE_ROBOT,
        action_args={"direction": direction, "speed": speed, "duration_s": duration_s},
    )


def _scan_obstacles(args: dict[str, Any], ctx: ActionContext) -> ActionResult:
    if not ctx.can_hardware:
        return ActionResult(result="Ultrasonic scanner is disabled right now.")
    mode = str(args.get("mode", "sweep")).strip().lower()
    if mode not in {"front", "sweep", "angle"}:
        mode = "sweep"
    angle = _clamp_int(args.get("angle", 90), 0, 180, default=90)
    return ActionResult(
        result=f"Scanning surroundings with ultrasonic sensor (mode={mode}, angle={angle}).",
        requested_action=SCAN_OBSTACLES,
        action_args={"mode": mode, "angle": angle},
    )


def _read_sensors(_args: dict[str, Any], ctx: ActionContext) -> ActionResult:
    if not ctx.can_hardware:
        return ActionResult(result="Robot sensors are disabled right now.")
    return ActionResult(
        result="Reading ultrasonic, LDR ambient light, servo positions, and motor status.",
        requested_action=READ_SENSORS,
    )


def _move_camera(args: dict[str, Any], ctx: ActionContext) -> ActionResult:
    if not ctx.can_hardware:
        return ActionResult(result="Camera pan/tilt servos are disabled right now.")
    pan = _clamp_int(args.get("pan", 90), 0, 180, default=90)
    tilt = _clamp_int(args.get("tilt", 90), 0, 180, default=90)
    return ActionResult(
        result=f"Moving camera mount to pan={pan} deg, tilt={tilt} deg.",
        requested_action=MOVE_CAMERA,
        action_args={"pan": pan, "tilt": tilt},
    )


def _clamp_int(raw: Any, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(round(float(raw)))))
    except (TypeError, ValueError):
        return default


def _clamp_float(raw: Any, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(raw)))
    except (TypeError, ValueError):
        return default


def build_builtin_actions() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(CAPTURE_IMAGE, _capture_image)
    registry.register(RUN_COMMAND, _run_command)
    registry.register(REMEMBER_MEMORY, _remember_memory)
    registry.register(RECALL_MEMORY, _recall_memory)
    registry.register(READ_FILE, _read_file)
    registry.register(MOVE_ROBOT, _move_robot)
    registry.register(SCAN_OBSTACLES, _scan_obstacles)
    registry.register(READ_SENSORS, _read_sensors)
    registry.register(MOVE_CAMERA, _move_camera)
    return registry
