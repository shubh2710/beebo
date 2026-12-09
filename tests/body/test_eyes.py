"""Eye shapes, animation timing, and drawing onto an off-screen surface (no window)."""

import random

import pygame

from body.eyes.animator import BLINK_SECONDS, EyeAnimator, EyeFrame
from body.eyes.renderer import BACKGROUND, EYE_COLOR, draw_eyes
from body.eyes.shapes import EXPRESSION_SHAPES, NEUTRAL, EyeShape, shapes_for
from shared.schemas.reaction import Expression


def test_every_expression_has_shapes() -> None:
    assert set(EXPRESSION_SHAPES) == set(Expression)


def test_blend_moves_toward_target() -> None:
    target = EyeShape(openness=0.0, upper_lid=1.0)
    half = NEUTRAL.blend(target, 0.5)
    assert half.openness == 0.5
    assert half.upper_lid == 0.5
    assert NEUTRAL.blend(target, 2.0) == target


def _settle(animator: EyeAnimator, seconds: float, dt: float = 1 / 30):
    frame = animator.update(0)
    for _ in range(round(seconds / dt)):
        frame = animator.update(dt)
    return frame


def test_animator_settles_on_expression_shape() -> None:
    animator = EyeAnimator(rng=random.Random(1))
    animator.set_expression(Expression.SLEEPY)
    _settle(animator, 1.5)
    # Sample just after a frame, avoiding a blink by comparing lid (not openness).
    frame = animator.update(1 / 30)
    target_left, _ = shapes_for(Expression.SLEEPY)
    assert abs(frame.left.upper_lid - target_left.upper_lid) < 0.01


def test_changing_expression_blinks() -> None:
    animator = EyeAnimator(rng=random.Random(1))
    animator.update(0)
    animator.set_expression(Expression.HAPPY)
    mid_blink = animator.update(BLINK_SECONDS / 2)
    assert mid_blink.left.openness < 0.2
    reopened = animator.update(BLINK_SECONDS)
    assert reopened.left.openness > 0.5


def test_gaze_stays_in_range() -> None:
    animator = EyeAnimator(rng=random.Random(7))
    for _ in range(3000):
        frame = animator.update(1 / 30)
        assert -1 <= frame.gaze_x <= 1
        assert -1 <= frame.gaze_y <= 1


def test_draw_eyes_on_offscreen_surface() -> None:
    surface = pygame.Surface((800, 480))
    frame = EyeAnimator(rng=random.Random(1)).update(0)
    draw_eyes(surface, frame)
    assert tuple(surface.get_at((240, 240)))[:3] == EYE_COLOR
    assert tuple(surface.get_at((400, 240)))[:3] == BACKGROUND
    assert tuple(surface.get_at((5, 5)))[:3] == BACKGROUND


def test_happy_lower_lid_cuts_the_bottom_of_the_eye() -> None:
    surface = pygame.Surface((800, 480))
    left, right = shapes_for(Expression.HAPPY)
    draw_eyes(surface, EyeFrame(left=left, right=right, gaze_x=0.0, gaze_y=0.0))
    # Eye spans y 120..360; the lower part near the centre line is cut away.
    assert tuple(surface.get_at((240, 340)))[:3] == BACKGROUND
    assert tuple(surface.get_at((240, 150)))[:3] == EYE_COLOR


def test_all_expressions_render_pet_face_with_ears_and_mouth() -> None:
    surface = pygame.Surface((800, 480))
    for expr in Expression:
        left, right = shapes_for(expr)
        frame = EyeFrame(left=left, right=right, gaze_x=0.0, gaze_y=0.0, expression=expr)
        draw_eyes(surface, frame, speaking=False)
        draw_eyes(surface, frame, speaking=True)
