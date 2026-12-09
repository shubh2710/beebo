"""Wake-word and voice listener tests (no microphone needed)."""

import logging
import threading

import numpy as np
import pytest

from body.audio.listener import VoiceListener, extract_after_wake_word
from body.communication.board import ReactionBoard
from body.communication.brain_client import ChatResult, LookStatus
from shared.constants import ACTION_CAPTURE_IMAGE
from shared.schemas.reaction import Expression, Reaction

_JPEG = b"\xff\xd8\xff\xd9"


def test_extract_wake_word_english_and_hindi() -> None:
    assert extract_after_wake_word("hello there") == (False, "")
    assert extract_after_wake_word("Beebo what is in my hand?") == (True, "what is in my hand?")
    assert extract_after_wake_word("hey beebo") == (True, "")
    assert extract_after_wake_word("बीबो यह क्या है?") == (True, "यह क्या है?")
    assert extract_after_wake_word("बिबो। तुम क्या कर सकती हो") == (True, "तुम क्या कर सकती हो")
    assert extract_after_wake_word("वीबो मौसम कैसा है") == (True, "मौसम कैसा है")


def test_parse_languages_supports_hi_en_bilingual() -> None:
    from body.audio.recognizer import parse_languages

    assert parse_languages("hi-en") == ["hi-IN", "en-IN"]
    assert parse_languages("en-hi") == ["en-IN", "hi-IN"]
    assert parse_languages("hinglish") == ["hi-IN", "en-IN"]
    assert parse_languages("hi-IN") == ["hi-IN"]
    assert parse_languages("hi-IN, en-IN") == ["hi-IN", "en-IN"]


class FakeChatBrain:
    """Records every call. `capture_first` makes BRAIN ask for a photo on the first call."""

    def __init__(self, capture_first: bool = False) -> None:
        self.capture_first = capture_first
        self.calls: list[tuple[str, bytes | None, bool]] = []

    def chat(
        self,
        text: str,
        jpeg: bytes | None = None,
        allow_capture: bool = True,
        allow_commands: bool = False,
        tool_result: str | None = None,
    ) -> ChatResult:
        self.calls.append((text, jpeg, allow_capture))
        if self.capture_first and jpeg is None and allow_capture:
            return ChatResult(LookStatus.OK, requested_action=ACTION_CAPTURE_IMAGE)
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


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _listener(
    brain: FakeChatBrain,
    speaker: FakeSpeaker | None = None,
    camera: bool = True,
    clock: FakeClock | None = None,
) -> tuple[VoiceListener, ReactionBoard]:
    board = ReactionBoard()
    listener = VoiceListener(
        brain=brain,
        board=board,
        speaker=speaker,
        capture_jpeg=lambda: _JPEG if camera else None,
        camera_ready=lambda: camera,
        follow_up_seconds=8.0,
        clock=clock or FakeClock(),
    )
    return listener, board


def test_plain_speech_without_wake_word_is_ignored(caplog: pytest.LogCaptureFixture) -> None:
    brain = FakeChatBrain()
    listener, _board = _listener(brain)
    with caplog.at_level(logging.INFO):
        assert listener.handle_transcript("just talking normally") is False
    assert brain.calls == []
    assert '[HEARD] "just talking normally"' in caplog.text


def test_wake_word_with_question_answers_and_speaks(caplog: pytest.LogCaptureFixture) -> None:
    brain = FakeChatBrain()
    speaker = FakeSpeaker()
    listener, board = _listener(brain, speaker)
    with caplog.at_level(logging.INFO):
        assert listener.handle_transcript("beebo what do you see") is True
    assert brain.calls == [("what do you see", None, True)]
    assert speaker.said == ["Hi! I see a bottle!"]
    assert board.expression() == Expression.HAPPY
    assert "[WAKE] heard 'beebo'" in caplog.text
    assert "[CHAT] BEEBO:" in caplog.text
    assert "[SAY]" in caplog.text


def test_photo_is_sent_only_when_brain_asks_for_it(caplog: pytest.LogCaptureFixture) -> None:
    brain = FakeChatBrain(capture_first=True)
    speaker = FakeSpeaker()
    listener, _board = _listener(brain, speaker)
    with caplog.at_level(logging.INFO):
        listener.handle_transcript("beebo what are you looking at")
    assert brain.calls == [
        ("what are you looking at", None, True),
        ("what are you looking at", _JPEG, False),
    ]
    assert "[SEE] BRAIN asked for a photo" in caplog.text
    assert speaker.said == ["Hi! I see a bottle!"]


def test_no_camera_answers_without_photo() -> None:
    brain = FakeChatBrain(capture_first=True)
    speaker = FakeSpeaker()
    listener, _board = _listener(brain, speaker, camera=False)
    listener.handle_transcript("beebo what are you looking at")
    # Capture is not allowed, so BRAIN answers in one round, without a photo.
    assert brain.calls == [("what are you looking at", None, False)]
    assert speaker.said == ["Hi! I see a bottle!"]


def test_wake_word_alone_opens_a_follow_up_window() -> None:
    brain = FakeChatBrain()
    clock = FakeClock()
    listener, _board = _listener(brain, FakeSpeaker(), clock=clock)

    assert listener.handle_transcript("hey beebo") is True
    assert brain.calls == []

    clock.now += 3
    assert listener.handle_transcript("tell me a joke") is True
    assert brain.calls == [("tell me a joke", None, True)]


def test_follow_up_window_expires() -> None:
    brain = FakeChatBrain()
    clock = FakeClock()
    listener, _board = _listener(brain, FakeSpeaker(), clock=clock)
    listener.handle_transcript("hey beebo")

    clock.now += 9
    assert listener.handle_transcript("this is not for you") is False
    assert brain.calls == []


class _FakeMic:
    """Plays back scripted audio blocks, then stops the listener."""

    sample_rate = 16000

    def __init__(self, blocks: list[bytes], stop: threading.Event) -> None:
        self._blocks = list(blocks)
        self._stop = stop

    def __enter__(self) -> "_FakeMic":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read(self, timeout: float) -> bytes | None:
        if self._blocks:
            return self._blocks.pop(0)
        self._stop.set()
        return None

    def drain(self) -> None:
        return None


class _ScriptedRecognizer:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pcm_sizes: list[int] = []

    def transcribe(self, pcm: bytes) -> str:
        self.pcm_sizes.append(len(pcm))
        return self.text


def test_run_loop_turns_a_spoken_phrase_into_a_request(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    silence = np.zeros(1600, dtype=np.int16).tobytes()
    speech = np.full(1600, 4000, dtype=np.int16).tobytes()
    stop = threading.Event()
    # About 1 s of room noise for calibration, 0.6 s of speech, then silence to end the phrase.
    blocks = [silence] * 10 + [speech] * 6 + [silence] * 10
    monkeypatch.setattr(
        "body.audio.listener.Microphone", lambda device="": _FakeMic(blocks, stop)
    )
    brain = FakeChatBrain()
    speaker = FakeSpeaker()
    listener, board = _listener(brain, speaker)
    recognizer = _ScriptedRecognizer("beebo what do you see")

    with caplog.at_level(logging.INFO):
        listener.run(stop, source=recognizer)

    assert recognizer.pcm_sizes  # one phrase was cut and sent to recognition
    assert brain.calls == [("what do you see", None, True)]
    assert speaker.said == ["Hi! I see a bottle!"]
    assert "[LISTEN] on" in caplog.text
    assert "[LISTEN] off" in caplog.text
    assert "[WAKE] heard 'beebo'" in caplog.text
    assert board.listening is False


def test_listener_executes_requested_pi_command_and_returns_output() -> None:
    from body.system.commands import CommandResult
    from shared.constants import ACTION_RUN_COMMAND

    class CommandBrain:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool, str | None]] = []

        def chat(
            self,
            text: str,
            jpeg: bytes | None = None,
            allow_capture: bool = True,
            allow_commands: bool = False,
            tool_result: str | None = None,
        ) -> ChatResult:
            self.calls.append((text, allow_commands, tool_result))
            if tool_result is None:
                return ChatResult(
                    LookStatus.OK,
                    requested_action=ACTION_RUN_COMMAND,
                    action_args={"command": "vcgencmd measure_temp"},
                )
            return ChatResult(LookStatus.OK, reply="Your Pi is 45°C!")

    brain = CommandBrain()
    speaker = FakeSpeaker()
    listener = VoiceListener(
        brain=brain,
        board=ReactionBoard(),
        speaker=speaker,
        capture_jpeg=lambda: None,
        camera_ready=lambda: False,
        run_command=lambda cmd: CommandResult(ok=True, output="temp=45.0'C", exit_code=0),
        commands_enabled=True,
    )
    assert listener.handle_transcript("beebo check pi temp") is True
    assert len(brain.calls) == 2
    assert brain.calls[0] == ("check pi temp", True, None)
    assert brain.calls[1][2] is not None and "temp=45.0'C" in brain.calls[1][2]
    assert speaker.said == ["Your Pi is 45°C!"]

