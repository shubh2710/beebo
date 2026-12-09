"""Pygame drawing for BEEBO's pet robot face (ears, eyes, cheeks, mouth, accents).

Only the main thread touches this module.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from body.eyes.animator import EyeFrame  # noqa: E402
from body.eyes.shapes import EyeShape  # noqa: E402
from shared.schemas.reaction import Expression  # noqa: E402

BACKGROUND = (0, 0, 0)
EYE_COLOR = (64, 220, 255)
GLINT_COLOR = (230, 250, 255)
EAR_OUTER_COLOR = (42, 165, 205)
EAR_INNER_COLOR = (255, 130, 175)
MOUTH_COLOR = (64, 220, 255)
TONGUE_COLOR = (255, 115, 160)
CHEEK_COLOR = (255, 105, 155)
TEAR_COLOR = (130, 225, 255)
SLEEPY_Z_COLOR = (110, 180, 220)
LISTENING_COLOR = (255, 60, 60)
LISTENING_RING_COLOR = (140, 30, 40)

# Neutral eye size and placement, relative to the screen.
_EYE_WIDTH = 0.26
_EYE_HEIGHT = 0.5
_EYE_CENTERS_X = (0.3, 0.7)
_GAZE_SHIFT = (0.08, 0.1)
_MIN_EYE_HEIGHT_PX = 4


def draw_eyes(
    surface: pygame.Surface,
    frame: EyeFrame,
    speaking: bool = False,
) -> None:
    """Draw the complete pet robot face: animated ears, eyes, cheeks, mouth, and accents."""

    surface.fill(BACKGROUND)
    width, height = surface.get_size()
    offset_x = frame.gaze_x * _GAZE_SHIFT[0] * width
    offset_y = frame.gaze_y * _GAZE_SHIFT[1] * height

    _draw_ears(surface, width, height, frame.expression, frame.elapsed_s)

    for center_x, shape, outer_is_left in (
        (_EYE_CENTERS_X[0], frame.left, True),
        (_EYE_CENTERS_X[1], frame.right, False),
    ):
        _draw_eye(
            surface,
            center=(center_x * width + offset_x, 0.5 * height + offset_y),
            base=(_EYE_WIDTH * width, _EYE_HEIGHT * height),
            shape=shape,
            outer_is_left=outer_is_left,
        )

    _draw_cheeks(surface, width, height, frame.expression, offset_x, offset_y)
    _draw_mouth(surface, width, height, frame.expression, frame.elapsed_s, speaking)
    _draw_expression_accents(surface, width, height, frame.expression, frame.elapsed_s)


def draw_listening_dot(surface: pygame.Surface, elapsed_s: float = 0.0) -> None:
    """Pulsing red dot in the top-right corner: the microphone is open."""

    width, _height = surface.get_size()
    center = (width - 20, 20)
    pulse = round(9 + 3 * math.sin(elapsed_s * 5.0))
    pygame.draw.circle(surface, LISTENING_RING_COLOR, center, pulse, width=2)
    pygame.draw.circle(surface, LISTENING_COLOR, center, 6)


def _draw_ears(
    surface: pygame.Surface,
    width: int,
    height: int,
    expression: Expression,
    elapsed_s: float,
) -> None:
    """Cute pet robot ears at top-left and top-right that perk, tilt, or droop by expression."""

    sway = math.sin(elapsed_s * 2.4) * 0.008
    # (left_tip_dx, left_tip_y, right_tip_dx, right_tip_y) in screen fractions.
    poses: dict[Expression, tuple[float, float, float, float]] = {
        Expression.NEUTRAL: (0.0, 0.03 + sway, 0.0, 0.03 - sway),
        Expression.HAPPY: (-0.015, 0.015 - abs(sway), 0.015, 0.015 - abs(sway)),
        Expression.CURIOUS: (-0.01, 0.02, 0.055, 0.095),
        Expression.SURPRISED: (-0.02, 0.01, 0.02, 0.01),
        Expression.SLEEPY: (-0.06, 0.13, 0.06, 0.13),
        Expression.SAD: (-0.07, 0.15, 0.07, 0.15),
    }
    l_dx, l_y, r_dx, r_y = poses.get(expression, poses[Expression.NEUTRAL])

    _draw_one_ear(
        surface,
        base_left=(round(width * 0.09), round(height * 0.19)),
        base_right=(round(width * 0.25), round(height * 0.16)),
        tip=(round(width * (0.14 + l_dx)), round(height * l_y)),
    )
    _draw_one_ear(
        surface,
        base_left=(round(width * 0.75), round(height * 0.16)),
        base_right=(round(width * 0.91), round(height * 0.19)),
        tip=(round(width * (0.86 + r_dx)), round(height * r_y)),
    )


def _draw_one_ear(
    surface: pygame.Surface,
    base_left: tuple[int, int],
    base_right: tuple[int, int],
    tip: tuple[int, int],
) -> None:
    pygame.draw.polygon(surface, EAR_OUTER_COLOR, [base_left, base_right, tip])
    # Inner glowing ear triangle, inset 28% toward the centroid.
    cx = (base_left[0] + base_right[0] + tip[0]) / 3
    cy = (base_left[1] + base_right[1] + tip[1]) / 3
    inner = [
        (round(p[0] + (cx - p[0]) * 0.34), round(p[1] + (cy - p[1]) * 0.34))
        for p in (base_left, base_right, tip)
    ]
    pygame.draw.polygon(surface, EAR_INNER_COLOR, inner)


def _draw_cheeks(
    surface: pygame.Surface,
    width: int,
    height: int,
    expression: Expression,
    offset_x: float,
    offset_y: float,
) -> None:
    """Cute rosy cheek ovals under the outer corners of the eyes."""

    if expression in (Expression.SLEEPY, Expression.SAD):
        return
    cheek_w = round(width * (0.085 if expression is Expression.HAPPY else 0.065))
    cheek_h = round(height * (0.042 if expression is Expression.HAPPY else 0.03))
    cy = round(height * 0.785 + offset_y * 0.5)
    for cx_frac in (0.17, 0.83):
        rect = pygame.Rect(0, 0, cheek_w, cheek_h)
        rect.center = (round(width * cx_frac + offset_x * 0.5), cy)
        pygame.draw.ellipse(surface, CHEEK_COLOR, rect)


def _draw_mouth(
    surface: pygame.Surface,
    width: int,
    height: int,
    expression: Expression,
    elapsed_s: float,
    speaking: bool,
) -> None:
    """Expressive pet mouth centered below the eyes, with talking motion when speaking."""

    cx = round(width * 0.5)
    cy = round(height * 0.83)
    stroke = max(3, round(height * 0.014))

    if speaking:
        open_h = round(height * (0.045 + 0.035 * abs(math.sin(elapsed_s * 14.0))))
        mouth_w = round(width * 0.095)
        rect = pygame.Rect(0, 0, mouth_w, max(8, open_h))
        rect.center = (cx, cy)
        pygame.draw.ellipse(surface, MOUTH_COLOR, rect, width=stroke)
        inner = rect.inflate(-stroke * 2, -stroke * 2)
        if inner.width > 4 and inner.height > 4:
            pygame.draw.ellipse(surface, TONGUE_COLOR, inner)
        return

    if expression is Expression.HAPPY:
        # Big cheerful open pet smile with cute pink tongue.
        mw = round(width * 0.14)
        mh = round(height * 0.09)
        rect = pygame.Rect(cx - mw // 2, cy - mh // 2, mw, mh)
        pygame.draw.arc(surface, MOUTH_COLOR, rect, math.pi, 2 * math.pi, stroke)
        pygame.draw.line(surface, MOUTH_COLOR, (rect.left, cy), (rect.right, cy), stroke)
        tongue = pygame.Rect(0, 0, round(mw * 0.42), round(mh * 0.45))
        tongue.center = (cx, cy + round(mh * 0.25))
        pygame.draw.ellipse(surface, TONGUE_COLOR, tongue)
    elif expression is Expression.SURPRISED:
        # Round cute "O" mouth.
        r = max(8, round(height * 0.042))
        pygame.draw.circle(surface, MOUTH_COLOR, (cx, cy), r, width=stroke)
    elif expression is Expression.CURIOUS:
        # Small curious tilted "o" slightly to one side.
        mw = round(width * 0.055)
        mh = round(height * 0.042)
        rect = pygame.Rect(0, 0, mw, mh)
        rect.center = (cx + round(width * 0.015), cy)
        pygame.draw.ellipse(surface, MOUTH_COLOR, rect, width=stroke)
    elif expression is Expression.SLEEPY:
        # Relaxed little sleepy "o" / gentle breathing oval.
        breathe = 1.0 + 0.2 * math.sin(elapsed_s * 1.8)
        mw = round(width * 0.045 * breathe)
        mh = round(height * 0.032 * breathe)
        rect = pygame.Rect(0, 0, max(8, mw), max(6, mh))
        rect.center = (cx, cy)
        pygame.draw.ellipse(surface, MOUTH_COLOR, rect, width=stroke)
    elif expression is Expression.SAD:
        # Soft downturned frown.
        mw = round(width * 0.11)
        mh = round(height * 0.07)
        rect = pygame.Rect(cx - mw // 2, cy - round(mh * 0.1), mw, mh)
        pygame.draw.arc(surface, MOUTH_COLOR, rect, 0, math.pi, stroke)
    else:
        # NEUTRAL: cute cat-pet "w" smile (:3).
        seg_w = round(width * 0.055)
        seg_h = round(height * 0.055)
        left_arc = pygame.Rect(cx - seg_w, cy - seg_h // 2, seg_w, seg_h)
        right_arc = pygame.Rect(cx, cy - seg_h // 2, seg_w, seg_h)
        pygame.draw.arc(surface, MOUTH_COLOR, left_arc, math.pi, 2 * math.pi, stroke)
        pygame.draw.arc(surface, MOUTH_COLOR, right_arc, math.pi, 2 * math.pi, stroke)


def _draw_expression_accents(
    surface: pygame.Surface,
    width: int,
    height: int,
    expression: Expression,
    elapsed_s: float,
) -> None:
    """Small extra visual cues for sleepy (floating z Z) and sad (shimmering tear)."""

    if expression is Expression.SLEEPY:
        drift = (elapsed_s * 0.5) % 1.0
        for i, scale in enumerate((0.65, 1.0)):
            zx = round(width * (0.86 + i * 0.04))
            zy = round(height * (0.34 - i * 0.08 - drift * 0.06))
            s = max(6, round(height * 0.032 * scale))
            pts = [(zx, zy), (zx + s, zy), (zx, zy + s), (zx + s, zy + s)]
            pygame.draw.lines(surface, SLEEPY_Z_COLOR, False, pts, max(2, round(s * 0.22)))
    elif expression is Expression.SAD:
        drop_y = round(height * (0.76 + 0.025 * math.sin(elapsed_s * 3.0)))
        drop_x = round(width * 0.19)
        r = max(4, round(height * 0.018))
        pygame.draw.polygon(
            surface,
            TEAR_COLOR,
            [(drop_x, drop_y - r * 2), (drop_x - r, drop_y), (drop_x + r, drop_y)],
        )
        pygame.draw.circle(surface, TEAR_COLOR, (drop_x, drop_y), r)


def _draw_eye(
    surface: pygame.Surface,
    center: tuple[float, float],
    base: tuple[float, float],
    shape: EyeShape,
    outer_is_left: bool,
) -> None:
    eye_w = base[0] * shape.width
    eye_h = max(_MIN_EYE_HEIGHT_PX, base[1] * shape.openness)
    rect = pygame.Rect(0, 0, round(eye_w), round(eye_h))
    rect.center = (round(center[0]), round(center[1]))
    radius = max(2, round(min(rect.width, rect.height) * 0.3))
    pygame.draw.rect(surface, EYE_COLOR, rect, border_radius=radius)

    if shape.upper_lid > 0 or shape.lid_tilt != 0:
        _draw_upper_lid(surface, rect, shape, outer_is_left)
    if shape.lower_lid > 0:
        _draw_lower_lid(surface, rect, shape)
    _draw_glint(surface, rect, shape)


def _draw_glint(surface: pygame.Surface, rect: pygame.Rect, shape: EyeShape) -> None:
    """Cute double highlight just below the upper lid, skipped when the open area is too small."""

    glint = max(2, round(rect.width * 0.09))
    lid_bottom = _clamp(shape.upper_lid + abs(shape.lid_tilt) * 0.25)
    y = rect.top + rect.height * (lid_bottom + 0.12) + glint
    visible_bottom = rect.bottom - rect.height * _clamp(shape.lower_lid)
    if y + glint * 2 > visible_bottom:
        return
    center = (rect.left + round(rect.width * 0.72), round(y))
    pygame.draw.circle(surface, GLINT_COLOR, center, glint)
    small = max(1, glint // 2)
    small_y = round(y + glint * 1.45)
    if small_y + small < visible_bottom:
        pygame.draw.circle(
            surface, GLINT_COLOR, (rect.left + round(rect.width * 0.60), small_y), small
        )


def _draw_upper_lid(
    surface: pygame.Surface, rect: pygame.Rect, shape: EyeShape, outer_is_left: bool
) -> None:
    inner = _clamp(shape.upper_lid - shape.lid_tilt * 0.25)
    outer = _clamp(shape.upper_lid + shape.lid_tilt * 0.25)
    left_cover, right_cover = (outer, inner) if outer_is_left else (inner, outer)
    margin = 2
    points = [
        (rect.left - margin, rect.top - margin),
        (rect.right + margin, rect.top - margin),
        (rect.right + margin, rect.top + rect.height * right_cover),
        (rect.left - margin, rect.top + rect.height * left_cover),
    ]
    pygame.draw.polygon(surface, BACKGROUND, points)


def _draw_lower_lid(surface: pygame.Surface, rect: pygame.Rect, shape: EyeShape) -> None:
    cover = rect.height * _clamp(shape.lower_lid)
    lid = pygame.Rect(0, 0, round(rect.width * 1.6), round(cover * 2 + rect.height))
    lid.midtop = (rect.centerx, round(rect.bottom - cover))
    pygame.draw.ellipse(surface, BACKGROUND, lid)


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


class EyeWindow:
    """The on-screen window (or full screen on the robot)."""

    def __init__(self, width: int, height: int, fullscreen: bool) -> None:
        pygame.display.init()
        flags = pygame.FULLSCREEN if fullscreen else 0
        size = (0, 0) if fullscreen else (width, height)
        self._screen = pygame.display.set_mode(size, flags)
        pygame.display.set_caption("BEEBO")
        if fullscreen:
            pygame.mouse.set_visible(False)
        self._clock = pygame.time.Clock()

    def should_close(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                return True
        return False

    def draw(self, frame: EyeFrame, listening: bool = False, speaking: bool = False) -> None:
        draw_eyes(self._screen, frame, speaking=speaking)
        if listening:
            draw_listening_dot(self._screen, frame.elapsed_s)
        pygame.display.flip()

    def tick(self, fps: int) -> float:
        """Wait for the next frame; return seconds since the previous one."""

        return self._clock.tick(fps) / 1000

    def close(self) -> None:
        pygame.display.quit()
