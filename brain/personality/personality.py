"""BEEBO's personality: keeps mood and short memory, and reacts to each observation."""

from __future__ import annotations

import time
from collections.abc import Callable

from brain.decision.engine import decide
from brain.personality.mood import Mood
from brain.personality.stimulus import ObjectMemory, Stimulus, perceive
from shared.schemas.reaction import Reaction
from shared.schemas.robot import RobotState
from shared.schemas.vision import Observation


class Personality:
    """Not thread-safe. BRAIN calls it from the event loop, one analysis at a time."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._last_update = clock()
        self._mood = Mood()
        self._memory = ObjectMemory()
        self._last_reaction: Reaction | None = None
        self._last_observation: Observation | None = None
        self._looks = 0

    def react(self, observation: Observation) -> Reaction:
        self._relax()
        stimulus = perceive(observation, self._memory)
        _feel(self._mood, stimulus)
        reaction = decide(stimulus, self._mood)
        self._memory.remember(observation.objects, stimulus.people)
        self._last_reaction = reaction
        self._last_observation = observation
        self._looks += 1
        return reaction

    def state(self) -> RobotState:
        self._relax()
        return RobotState(
            mood=self._mood.snapshot(),
            last_reaction=self._last_reaction,
            last_observation=self._last_observation,
            looks=self._looks,
        )

    def _relax(self) -> None:
        now = self._clock()
        self._mood.relax(now - self._last_update)
        self._last_update = now


def _feel(mood: Mood, stimulus: Stimulus) -> None:
    if stimulus.dark:
        mood.nudge(energy=-0.15)
    if stimulus.people:
        mood.nudge(energy=0.2, happiness=0.25)
    if stimulus.animals:
        mood.nudge(energy=0.25, happiness=0.3)
    novelty = min(len(stimulus.new_objects), 3)
    if novelty:
        mood.nudge(energy=0.05 * novelty, curiosity=0.15 * novelty)
    if not novelty and not stimulus.people and not stimulus.animals:
        mood.nudge(happiness=-0.03, curiosity=-0.05)
