"""Wake-word and voice listener tests (no microphone needed)."""

from body.audio.listener import VoiceListener, extract_after_wake_word
from body.communication.board import ReactionBoard
from body.communication.brain_client import ChatResult, LookStatus
from shared.schemas.reaction import Expression, Reaction


def test_extract_wake_word_english_and_hindi() -> None:
    assert extract_after_wake_word("hello there") == (False, "")
    assert extract_after_wake_word("Beebo what is in my hand?") == (True, "what is in my hand?")
    assert extract_after_wake_word("hey beebo") == (True, "")
    assert extract_after_wake_word("बीबो यह क्या है?") == (True, "यह क्या है?")


class FakeChatBrain:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bytes | None]] = []

    def chat(self, text: str, jpeg: bytes | None = None) -> ChatResult:
        self.calls.append((text, jpeg))
        return ChatResult(
            status=LookStatus.OK,
            reply="Hi! I see a bottle!",
            reaction=Reaction(expression=Expression.HAPPY, reason="Chatting."),
        )


class FakeSpeaker:
    def __init__(self) -> None:
        self.said: list[str] = []

    def say(self, text: str) -> bool:
        self.said.append(text)
        return True

    def close(self) -> None:
        pass


def test_voice_listener_activates_and_speaks_reply() -> None:
    brain = FakeChatBrain()
    board = ReactionBoard()
    speaker = FakeSpeaker()
    listener = VoiceListener(
        brain=brain,
        board=board,
        speaker=speaker,
        get_latest_jpeg=lambda: b"\xff\xd8\xff\xd9",
    )

    assert listener.handle_transcript("just talking normally") is False
    assert listener.handle_transcript("beebo what do you see") is True
    assert brain.calls == [("what do you see", b"\xff\xd8\xff\xd9")]
    assert speaker.said == ["Hi! I see a bottle!"]
    assert board.expression() == Expression.HAPPY
