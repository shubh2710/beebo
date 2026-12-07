"""Eye shapes per expression, as plain numbers so they can be blended and tested."""

from __future__ import annotations

from dataclasses import dataclass, fields

from shared.schemas.reaction import Expression


@dataclass(frozen=True)
class EyeShape:
    """One eye. Sizes are relative to the neutral eye; lids are fractions of eye height."""

    openness: float = 1.0
    width: float = 1.0
    # Flat upper lid covering this fraction from the top (sleepy).
    upper_lid: float = 0.0
    # Positive lowers the outer corner of the upper lid (sad); negative lowers the inner one.
    lid_tilt: float = 0.0
    # Curved lower lid pushing up from the bottom (happy "smiling" eyes).
    lower_lid: float = 0.0

    def blend(self, target: EyeShape, amount: float) -> EyeShape:
        """Move `amount` (0..1) of the way toward target."""

        amount = min(1.0, max(0.0, amount))
        values: dict[str, float] = {}
        for f in fields(self):
            start = getattr(self, f.name)
            values[f.name] = start + (getattr(target, f.name) - start) * amount
        return EyeShape(**values)


NEUTRAL = EyeShape()

# (left eye, right eye) as seen by the viewer.
EXPRESSION_SHAPES: dict[Expression, tuple[EyeShape, EyeShape]] = {
    Expression.NEUTRAL: (NEUTRAL, NEUTRAL),
    Expression.HAPPY: (
        EyeShape(openness=1.0, width=1.05, lower_lid=0.45),
        EyeShape(openness=1.0, width=1.05, lower_lid=0.45),
    ),
    Expression.CURIOUS: (
        EyeShape(openness=0.85, upper_lid=0.25, lid_tilt=-0.3),
        EyeShape(openness=1.15, width=1.05),
    ),
    Expression.SURPRISED: (
        EyeShape(openness=1.25, width=0.9),
        EyeShape(openness=1.25, width=0.9),
    ),
    Expression.SLEEPY: (
        EyeShape(openness=0.9, upper_lid=0.55),
        EyeShape(openness=0.9, upper_lid=0.55),
    ),
    Expression.SAD: (
        EyeShape(openness=0.95, upper_lid=0.25, lid_tilt=0.8),
        EyeShape(openness=0.95, upper_lid=0.25, lid_tilt=0.8),
    ),
}


def shapes_for(expression: Expression) -> tuple[EyeShape, EyeShape]:
    return EXPRESSION_SHAPES.get(expression, (NEUTRAL, NEUTRAL))
