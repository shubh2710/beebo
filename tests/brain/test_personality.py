"""Mood, perception and decision rules. No AI involved; a fake clock drives time."""

from brain.decision.engine import decide
from brain.personality.mood import Mood
from brain.personality.personality import Personality
from brain.personality.stimulus import ObjectMemory, Stimulus, perceive
from shared.schemas.reaction import Expression
from shared.schemas.vision import Observation


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _obs(objects: list[str], description: str = "A room.") -> Observation:
    return Observation(description=description, objects=objects, scene="indoor")


def _stimulus(**overrides: object) -> Stimulus:
    values: dict[str, object] = {
        "people": False,
        "animals": False,
        "dark": False,
        "new_objects": (),
        "people_arrived": False,
        "first_look": False,
    }
    values.update(overrides)
    return Stimulus(**values)  # type: ignore[arg-type]


def test_mood_is_clamped() -> None:
    mood = Mood()
    mood.nudge(energy=5, happiness=-5)
    assert mood.energy == 1.0
    assert mood.happiness == 0.0


def test_mood_relaxes_toward_baseline_and_drains_energy() -> None:
    mood = Mood(energy=0.7, happiness=0.9, curiosity=0.0)
    mood.relax(600)
    assert mood.energy < 0.7
    assert 0.5 <= mood.happiness < 0.9
    assert 0.0 < mood.curiosity <= 0.4


def test_perceive_people_animals_and_new_objects() -> None:
    memory = ObjectMemory()
    memory.remember(["cup"], people=False)
    stimulus = perceive(_obs(["Young Woman", "black cat", "cup", "lamp"]), memory)
    assert stimulus.people
    assert stimulus.animals
    assert stimulus.people_arrived
    assert stimulus.new_objects == ("young woman", "black cat", "lamp")
    assert not stimulus.first_look


def test_perceive_dark_only_without_objects() -> None:
    memory = ObjectMemory()
    assert perceive(_obs([], "The image is too dark to see."), memory).dark
    assert not perceive(_obs(["lamp"], "A dark room with a lamp."), memory).dark


def test_memory_forgets_old_looks() -> None:
    memory = ObjectMemory(looks=2)
    memory.remember(["cup"], people=False)
    memory.remember(["lamp"], people=False)
    memory.remember(["book"], people=False)
    assert memory.known() == {"lamp", "book"}


def test_decision_priorities() -> None:
    calm = Mood(energy=0.7, happiness=0.5, curiosity=0.7)
    assert decide(_stimulus(dark=True, people=True), calm).expression == Expression.SLEEPY
    assert decide(_stimulus(people=True, people_arrived=True), calm).expression == (
        Expression.SURPRISED
    )
    assert decide(_stimulus(animals=True), calm).expression == Expression.HAPPY
    assert decide(_stimulus(new_objects=("lamp",)), calm).expression == Expression.CURIOUS
    assert decide(_stimulus(), Mood(energy=0.1)).expression == Expression.SLEEPY
    assert decide(_stimulus(), Mood(happiness=0.1)).expression == Expression.SAD
    assert decide(_stimulus(), Mood()).expression == Expression.NEUTRAL


def test_personality_reacts_and_tracks_state() -> None:
    clock = FakeClock()
    personality = Personality(clock=clock)

    first = personality.react(_obs(["desk", "lamp"]))
    assert first.expression == Expression.CURIOUS

    clock.now += 5
    second = personality.react(_obs(["desk", "lamp", "person"]))
    assert second.expression == Expression.SURPRISED

    clock.now += 5
    third = personality.react(_obs(["desk", "lamp", "person"]))
    assert third.expression == Expression.HAPPY

    state = personality.state()
    assert state.looks == 3
    assert state.last_reaction == third
    assert state.last_observation is not None
    assert "person" in state.last_observation.objects


def test_long_idle_makes_beebo_sleepy() -> None:
    clock = FakeClock()
    personality = Personality(clock=clock)
    personality.react(_obs(["desk"]))
    clock.now += 30 * 60
    assert personality.react(_obs(["desk"])).expression == Expression.SLEEPY


def test_nothing_new_for_a_while_makes_beebo_sad() -> None:
    clock = FakeClock()
    personality = Personality(clock=clock)
    personality.react(_obs(["desk"]))
    reactions = []
    for _ in range(10):
        clock.now += 3
        reactions.append(personality.react(_obs(["desk"])).expression)
    assert reactions[0] == Expression.NEUTRAL
    assert reactions[-1] == Expression.SAD
