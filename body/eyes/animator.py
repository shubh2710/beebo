"""Eye and pet-face animation state: smooth expression changes, blinking, gaze, and motion."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from body.eyes.shapes import NEUTRAL, EyeShape, shapes_for
from shared.schemas.reaction import Expression

# Higher is faster. Shapes settle in roughly 1/speed seconds.
SHAPE_SPEED = 8.0
GAZE_SPEED = 14.0
BLINK_SECONDS = 0.16

_BLINK_GAP = {Expression.SLEEPY: (4.0, 8.0)}
_DEFAULT_BLINK_GAP = (2.0, 6.0)
_GAZE_GAP = {Expression.CURIOUS: (0.6, 1.8), Expression.SLEEPY: (3.0, 7.0)}
_DEFAULT_GAZE_GAP = (1.0, 4.0)
_GAZE_RANGE = (0.6, 0.4)


@dataclass(frozen=True)
class EyeFrame:
    """Everything the renderer needs for one frame. Gaze is in -1..1 on each axis."""

    left: EyeShape
    right: EyeShape
    gaze_x: float
    gaze_y: float
    expression: Expression = Expression.NEUTRAL
    elapsed_s: float = 0.0


class EyeAnimator:
    """Pure state machine; call update(dt) once per rendered frame."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self._expression = Expression.NEUTRAL
        self._left = NEUTRAL
        self._right = NEUTRAL
        self._gaze = (0.0, 0.0)
        self._gaze_target = (0.0, 0.0)
        self._blink_elapsed: float | None = None
        self._until_blink = self._next_gap(_BLINK_GAP, _DEFAULT_BLINK_GAP)
        self._until_gaze = self._next_gap(_GAZE_GAP, _DEFAULT_GAZE_GAP)
        self._elapsed_s = 0.0

    @property
    def expression(self) -> Expression:
        return self._expression

    def set_expression(self, expression: Expression) -> None:
        if expression == self._expression:
            return
        self._expression = expression
        # Blink on every change; it reads as a natural reaction and hides the shape jump.
        self._start_blink()

    def update(self, dt: float) -> EyeFrame:
        dt = max(0.0, min(dt, 0.25))
        self._elapsed_s += dt
        target_left, target_right = shapes_for(self._expression)
        shape_step = 1 - math.exp(-SHAPE_SPEED * dt)
        self._left = self._left.blend(target_left, shape_step)
        self._right = self._right.blend(target_right, shape_step)

        self._update_gaze(dt)
        lid = self._update_blink(dt)
        return EyeFrame(
            left=replace(self._left, openness=self._left.openness * lid),
            right=replace(self._right, openness=self._right.openness * lid),
            gaze_x=self._gaze[0],
            gaze_y=self._gaze[1],
            expression=self._expression,
            elapsed_s=self._elapsed_s,
        )

    def _update_gaze(self, dt: float) -> None:
        self._until_gaze -= dt
        if self._until_gaze <= 0:
            self._until_gaze = self._next_gap(_GAZE_GAP, _DEFAULT_GAZE_GAP)
            if self._rng.random() < 0.3:
                self._gaze_target = (0.0, 0.0)
            else:
                self._gaze_target = (
                    self._rng.uniform(-_GAZE_RANGE[0], _GAZE_RANGE[0]),
                    self._rng.uniform(-_GAZE_RANGE[1], _GAZE_RANGE[1]),
                )
        step = 1 - math.exp(-GAZE_SPEED * dt)
        self._gaze = (
            self._gaze[0] + (self._gaze_target[0] - self._gaze[0]) * step,
            self._gaze[1] + (self._gaze_target[1] - self._gaze[1]) * step,
        )

    def _update_blink(self, dt: float) -> float:
        """Return the openness multiplier: 1 open, 0 closed."""

        elapsed = self._blink_elapsed
        if elapsed is None:
            self._until_blink -= dt
            if self._until_blink > 0:
                return 1.0
            elapsed = 0.0
        elapsed += dt
        self._blink_elapsed = elapsed
        progress = elapsed / BLINK_SECONDS
        if progress >= 1:
            self._blink_elapsed = None
            self._until_blink = self._next_gap(_BLINK_GAP, _DEFAULT_BLINK_GAP)
            return 1.0
        return abs(1 - 2 * progress)

    def _start_blink(self) -> None:
        self._blink_elapsed = 0.0

    def _next_gap(
        self, table: dict[Expression, tuple[float, float]], default: tuple[float, float]
    ) -> float:
        low, high = table.get(self._expression, default)
        return self._rng.uniform(low, high)
