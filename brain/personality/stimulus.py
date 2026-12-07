"""Turn an observation into the few facts the personality cares about."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

from shared.schemas.vision import Observation

PEOPLE_WORDS = frozenset(
    {"person", "people", "man", "woman", "boy", "girl", "child", "kid", "baby", "face", "human"}
)
ANIMAL_WORDS = frozenset(
    {"cat", "dog", "kitten", "puppy", "bird", "animal", "pet", "hamster", "rabbit"}
)
DARK_WORDS = frozenset({"dark", "darkness", "black", "unclear", "blurry", "blurred", "dim"})

# How many recent looks count as "already seen" when deciding what is new.
MEMORY_LOOKS = 5

_WORD = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class Stimulus:
    people: bool
    animals: bool
    dark: bool
    new_objects: tuple[str, ...]
    people_arrived: bool
    first_look: bool


class ObjectMemory:
    """Remembers the object names from the last few looks."""

    def __init__(self, looks: int = MEMORY_LOOKS) -> None:
        self._recent: deque[frozenset[str]] = deque(maxlen=looks)
        self._saw_people = False

    @property
    def empty(self) -> bool:
        return not self._recent

    @property
    def saw_people(self) -> bool:
        return self._saw_people

    def known(self) -> set[str]:
        return set().union(*self._recent) if self._recent else set()

    def remember(self, objects: list[str], people: bool) -> None:
        self._recent.append(frozenset(_normalize(name) for name in objects))
        self._saw_people = people


def perceive(observation: Observation, memory: ObjectMemory) -> Stimulus:
    """Read the observation against memory. Does not update the memory."""

    names = [_normalize(name) for name in observation.objects]
    people = any(_words(name) & PEOPLE_WORDS for name in names)
    animals = any(_words(name) & ANIMAL_WORDS for name in names)
    dark = not names and bool(_words(observation.description.lower()) & DARK_WORDS)
    known = memory.known()
    new_objects = tuple(name for name in names if name not in known)
    return Stimulus(
        people=people,
        animals=animals,
        dark=dark,
        new_objects=new_objects,
        people_arrived=people and not memory.saw_people and not memory.empty,
        first_look=memory.empty,
    )


def _normalize(name: str) -> str:
    return name.strip().lower()


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text))
