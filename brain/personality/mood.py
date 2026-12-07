"""BEEBO's mood: three levels between 0 and 1 that change with what it sees and with time."""

from __future__ import annotations

from dataclasses import dataclass

from shared.schemas.robot import MoodSnapshot

BASE_HAPPINESS = 0.5
BASE_CURIOSITY = 0.4

# Per minute without stimulation. Energy drains until BEEBO gets sleepy (~15 minutes from
# the starting level); happiness and curiosity drift back toward their baselines.
ENERGY_DRAIN_PER_MINUTE = 0.03
HAPPINESS_DRIFT_PER_MINUTE = 0.02
CURIOSITY_DRIFT_PER_MINUTE = 0.05


@dataclass
class Mood:
    energy: float = 0.7
    happiness: float = BASE_HAPPINESS
    curiosity: float = BASE_CURIOSITY

    def nudge(self, energy: float = 0.0, happiness: float = 0.0, curiosity: float = 0.0) -> None:
        self.energy = _clamp(self.energy + energy)
        self.happiness = _clamp(self.happiness + happiness)
        self.curiosity = _clamp(self.curiosity + curiosity)

    def relax(self, elapsed_seconds: float) -> None:
        if elapsed_seconds <= 0:
            return
        minutes = elapsed_seconds / 60
        self.energy = _clamp(self.energy - ENERGY_DRAIN_PER_MINUTE * minutes)
        self.happiness = _toward(
            self.happiness, BASE_HAPPINESS, HAPPINESS_DRIFT_PER_MINUTE * minutes
        )
        self.curiosity = _toward(
            self.curiosity, BASE_CURIOSITY, CURIOSITY_DRIFT_PER_MINUTE * minutes
        )

    def snapshot(self) -> MoodSnapshot:
        return MoodSnapshot(
            energy=round(self.energy, 3),
            happiness=round(self.happiness, 3),
            curiosity=round(self.curiosity, 3),
        )


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def _toward(value: float, target: float, step: float) -> float:
    if value < target:
        return min(target, value + step)
    return max(target, value - step)
