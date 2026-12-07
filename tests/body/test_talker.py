"""What BEEBO says and when it stays quiet. A fake speaker stands in for the voice."""

from body.audio.talker import Talker, sentence
from shared.schemas.reaction import Expression, Reaction
from shared.schemas.vision import Observation


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeSpeaker:
    def __init__(self) -> None:
        self.said: list[str] = []
        self.busy = False
        self.closed = False

    def say(self, text: str) -> bool:
        if self.busy:
            return False
        self.said.append(text)
        return True

    def close(self) -> None:
        self.closed = True


def _obs(description: str = "A person is sitting nearby.") -> Observation:
    return Observation(description=description, objects=["person"], scene="indoor")


def _reaction(expression: Expression = Expression.HAPPY) -> Reaction:
    return Reaction(expression=expression, reason="test")


def test_sentence_adds_a_reaction_sound() -> None:
    assert sentence(_obs(), _reaction(Expression.HAPPY)) == "Hello! A person is sitting nearby."
    assert sentence(_obs(), _reaction(Expression.SURPRISED)).startswith("Oh!")
    assert sentence(_obs(), _reaction(Expression.NEUTRAL)) == "A person is sitting nearby."


def test_long_descriptions_are_shortened_at_a_word() -> None:
    text = sentence(_obs("word " * 100), _reaction(Expression.NEUTRAL))
    assert len(text) <= 250
    assert text.endswith("word")


def test_speaks_then_waits_for_the_interval() -> None:
    speaker, clock = FakeSpeaker(), FakeClock()
    talker = Talker(speaker, min_interval_seconds=10, clock=clock)
    assert talker.maybe_say(_obs("A desk."), _reaction())
    clock.now += 5
    assert not talker.maybe_say(_obs("A lamp."), _reaction())
    clock.now += 6
    assert talker.maybe_say(_obs("A lamp."), _reaction())
    assert speaker.said == ["Hello! A desk.", "Hello! A lamp."]


def test_does_not_repeat_itself() -> None:
    speaker, clock = FakeSpeaker(), FakeClock()
    talker = Talker(speaker, min_interval_seconds=0, clock=clock)
    assert talker.maybe_say(_obs(), _reaction())
    clock.now += 60
    assert not talker.maybe_say(_obs(), _reaction())
    assert len(speaker.said) == 1


def test_busy_speaker_does_not_use_up_the_interval() -> None:
    speaker, clock = FakeSpeaker(), FakeClock()
    talker = Talker(speaker, min_interval_seconds=10, clock=clock)
    speaker.busy = True
    assert not talker.maybe_say(_obs(), _reaction())
    speaker.busy = False
    assert talker.maybe_say(_obs(), _reaction())


def test_close_closes_the_speaker() -> None:
    speaker = FakeSpeaker()
    Talker(speaker, 0).close()
    assert speaker.closed
