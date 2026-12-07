"""Decides what BEEBO says about what it sees, and when to stay quiet."""

from __future__ import annotations

import time
from collections.abc import Callable

from body.audio.speaker import Speaker
from shared.schemas.reaction import Expression, Reaction
from shared.schemas.vision import Observation

_MAX_SPOKEN_CHARS = 250
_OPENERS = {
    Expression.HAPPY: "Hello!",
    Expression.CURIOUS: "Hmm.",
    Expression.SURPRISED: "Oh!",
}


def sentence(observation: Observation, reaction: Reaction) -> str:
    """What BEEBO says: a short reaction sound, then what the model saw."""

    text = observation.description
    if len(text) > _MAX_SPOKEN_CHARS:
        text = text[:_MAX_SPOKEN_CHARS].rsplit(" ", 1)[0]
    opener = _OPENERS.get(reaction.expression)
    return f"{opener} {text}" if opener else text


class Talker:
    """Speaks at most once per interval, never repeats itself, and never queues speech."""

    def __init__(
        self,
        speaker: Speaker,
        min_interval_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._speaker = speaker
        self._min_interval = min_interval_seconds
        self._clock = clock
        self._last_text: str | None = None
        self._last_at: float | None = None

    def maybe_say(self, observation: Observation, reaction: Reaction) -> bool:
        text = sentence(observation, reaction)
        if text == self._last_text:
            return False
        now = self._clock()
        if self._last_at is not None and now - self._last_at < self._min_interval:
            return False
        if not self._speaker.say(text):
            return False
        self._last_text = text
        self._last_at = now
        return True

    def close(self) -> None:
        self._speaker.close()
