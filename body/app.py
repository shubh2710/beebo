"""Main-thread loops: draw the pet face (or log expressions when there is no display)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from body.communication.board import ReactionBoard
from body.eyes.animator import EyeAnimator
from shared.schemas.reaction import Expression

logger = logging.getLogger(__name__)

_HEADLESS_POLL_SECONDS = 0.2


def run_eyes(
    board: ReactionBoard,
    stop: threading.Event,
    width: int,
    height: int,
    fullscreen: bool,
    fps: int,
    deadline: float | None,
    is_speaking: Callable[[], bool] | None = None,
) -> None:
    """Render until the window closes, `stop` is set, or the deadline passes."""

    from body.eyes.renderer import EyeWindow

    window = EyeWindow(width, height, fullscreen)
    animator = EyeAnimator()
    try:
        dt = 0.0
        while not stop.is_set() and not _past(deadline):
            if window.should_close():
                break
            _show(animator, board.expression())
            speaking = bool(is_speaking()) if is_speaking is not None else False
            window.draw(animator.update(dt), board.listening, speaking=speaking)
            dt = window.tick(fps)
    finally:
        window.close()


def run_headless(board: ReactionBoard, stop: threading.Event, deadline: float | None) -> None:
    """No screen (for example over SSH on the Pi): log each expression change instead."""

    current: Expression | None = None
    while not stop.is_set() and not _past(deadline):
        expression = board.expression()
        if expression != current:
            logger.info("expression: %s", expression.value, extra={"expression": expression.value})
            current = expression
        stop.wait(_HEADLESS_POLL_SECONDS)


def _show(animator: EyeAnimator, expression: Expression) -> None:
    if expression != animator.expression:
        logger.info("expression: %s", expression.value, extra={"expression": expression.value})
        animator.set_expression(expression)


def _past(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline
