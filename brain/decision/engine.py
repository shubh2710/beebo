"""Rule-based decision engine: stimulus + mood in, one reaction out. No AI call here."""

from __future__ import annotations

from brain.personality.mood import Mood
from brain.personality.stimulus import Stimulus
from shared.schemas.reaction import Expression, Reaction

SLEEPY_ENERGY = 0.25
SAD_HAPPINESS = 0.3
CURIOUS_LEVEL = 0.5


def decide(stimulus: Stimulus, mood: Mood) -> Reaction:
    """Pick the expression. Rules are checked in priority order."""

    if stimulus.dark:
        return Reaction(expression=Expression.SLEEPY, reason="It is too dark to see.")
    if stimulus.people_arrived:
        return Reaction(expression=Expression.SURPRISED, reason="Someone just appeared.")
    if stimulus.animals:
        return Reaction(expression=Expression.HAPPY, reason="An animal friend is here.")
    if stimulus.people:
        return Reaction(expression=Expression.HAPPY, reason="A person is here.")
    if stimulus.new_objects and mood.curiosity >= CURIOUS_LEVEL:
        names = ", ".join(stimulus.new_objects[:3])
        return Reaction(expression=Expression.CURIOUS, reason=f"Something new: {names}"[:120])
    if mood.energy < SLEEPY_ENERGY:
        return Reaction(expression=Expression.SLEEPY, reason="Nothing is happening.")
    if mood.happiness < SAD_HAPPINESS:
        return Reaction(expression=Expression.SAD, reason="Feeling lonely.")
    return Reaction(expression=Expression.NEUTRAL, reason="All calm.")
