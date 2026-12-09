"""Pygame drawing for the eyes. Only the main thread touches this module."""

from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from body.eyes.animator import EyeFrame  # noqa: E402
from body.eyes.shapes import EyeShape  # noqa: E402

BACKGROUND = (0, 0, 0)
EYE_COLOR = (64, 220, 255)
GLINT_COLOR = (230, 250, 255)
LISTENING_COLOR = (255, 60, 60)

# Neutral eye size and placement, relative to the screen.
_EYE_WIDTH = 0.26
_EYE_HEIGHT = 0.5
_EYE_CENTERS_X = (0.3, 0.7)
_GAZE_SHIFT = (0.08, 0.1)
_MIN_EYE_HEIGHT_PX = 4


def draw_eyes(surface: pygame.Surface, frame: EyeFrame) -> None:
    surface.fill(BACKGROUND)
    width, height = surface.get_size()
    offset_x = frame.gaze_x * _GAZE_SHIFT[0] * width
    offset_y = frame.gaze_y * _GAZE_SHIFT[1] * height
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


def draw_listening_dot(surface: pygame.Surface) -> None:
    """Small red dot in the top-right corner: the microphone is open."""

    width, _height = surface.get_size()
    pygame.draw.circle(surface, LISTENING_COLOR, (width - 16, 16), 6)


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
    """Small highlight just below the upper lid, skipped when the open area is too small."""

    glint = max(2, round(rect.width * 0.09))
    lid_bottom = _clamp(shape.upper_lid + abs(shape.lid_tilt) * 0.25)
    y = rect.top + rect.height * (lid_bottom + 0.12) + glint
    visible_bottom = rect.bottom - rect.height * _clamp(shape.lower_lid)
    if y + glint * 2 > visible_bottom:
        return
    center = (rect.left + round(rect.width * 0.72), round(y))
    pygame.draw.circle(surface, GLINT_COLOR, center, glint)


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

    def draw(self, frame: EyeFrame, listening: bool = False) -> None:
        draw_eyes(self._screen, frame)
        if listening:
            draw_listening_dot(self._screen)
        pygame.display.flip()

    def tick(self, fps: int) -> float:
        """Wait for the next frame; return seconds since the previous one."""

        return self._clock.tick(fps) / 1000

    def close(self) -> None:
        pygame.display.quit()
