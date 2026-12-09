"""Voice selection and the child-process speaker. No sound is played."""

import subprocess

import pytest

from body.audio import speaker as speaker_module
from body.audio.speaker import SystemSpeaker, pick_backend


def _which(*available: str):
    return lambda name: f"/bin/{name}" if name in available else None


def test_windows_passes_text_through_the_environment() -> None:
    backend = pick_backend("win32", _which("powershell"))
    assert backend is not None
    command, env = backend('He said "hi"; Remove-Item *', 3)
    assert command[0] == "/bin/powershell"
    assert "Remove-Item" not in " ".join(command)
    assert "$s.Rate = 3" in command[-1]
    assert env == {"BEEBO_SAY_TEXT": 'He said "hi"; Remove-Item *'}


def test_linux_prefers_espeak_ng_and_maps_rate() -> None:
    backend = pick_backend("linux", _which("espeak", "espeak-ng", "spd-say"))
    assert backend is not None
    command, env = backend("hello", 2)
    assert command == ["/bin/espeak-ng", "-v", "en+f4", "-p", "78", "-s", "205", "--", "hello"]
    assert env == {}
    hi_command, _ = backend("नमस्ते", 0)
    assert hi_command[:3] == ["/bin/espeak-ng", "-v", "hi+f4"]


def test_linux_falls_back_to_spd_say() -> None:
    backend = pick_backend("linux", _which("spd-say"))
    assert backend is not None
    assert backend("hello", 1)[0] == [
        "/bin/spd-say",
        "-w",
        "-t",
        "child_female",
        "-l",
        "en",
        "-p",
        "40",
        "-r",
        "10",
        "--",
        "hello",
    ]


def test_no_voice_available() -> None:
    assert pick_backend("linux", _which()) is None
    assert pick_backend("win32", _which()) is None
    assert pick_backend("darwin", _which("say")) is None


class FakeProcess:
    def __init__(self) -> None:
        self.running = True
        self.terminated = False

    def poll(self) -> int | None:
        return None if self.running else 0

    def terminate(self) -> None:
        self.terminated = True
        self.running = False


def test_speaker_does_not_overlap_and_can_be_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[FakeProcess] = []

    def fake_popen(*_args: object, **_kwargs: object) -> FakeProcess:
        process = FakeProcess()
        started.append(process)
        return process

    monkeypatch.setattr(speaker_module.subprocess, "Popen", fake_popen)
    speaker = SystemSpeaker(lambda text, _rate: (["say", text], {}))

    assert speaker.say("one")
    assert not speaker.say("two")
    started[0].running = False
    assert speaker.say("three")
    speaker.close()
    assert started[1].terminated
    assert len(started) == 2


def test_speaker_gives_up_when_the_program_cannot_start(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_popen(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("no such program")

    monkeypatch.setattr(speaker_module.subprocess, "Popen", broken_popen)
    speaker = SystemSpeaker(lambda text, _rate: (["nope", text], {}))
    assert not speaker.say("hello")
    assert not speaker.say("again")
    assert isinstance(subprocess.DEVNULL, int)


def test_clean_for_speech_strips_emojis_and_markdown() -> None:
    from body.audio.speaker import clean_for_speech

    assert clean_for_speech("Hello! 😊🎉 **Beebo** here 🤖") == "Hello! Beebo here"
    assert clean_for_speech("नमस्ते दोस्त! ❤️✨") == "नमस्ते दोस्त!"
    assert clean_for_speech("😊🎉") == ""


def test_google_cloud_speaker_uses_unified_chirp_voice_for_hindi_and_english() -> None:
    import io
    import wave
    from types import SimpleNamespace

    from body.audio.speaker import (
        GoogleCloudSpeaker,
        build_ssml,
        compute_amplitude_envelope,
    )

    calls: list[dict[str, object]] = []

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x20" * 2400)
    fake_wav = buf.getvalue()

    class FakeTtsClient:
        def synthesize_speech(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return SimpleNamespace(audio_content=fake_wav)

    speaker = GoogleCloudSpeaker(
        voice_hi="hi-IN-Chirp3-HD-Aoede",
        voice_en="en-IN-Chirp3-HD-Aoede",
        speaking_rate=0.95,
        tts_client=FakeTtsClient(),
    )

    out_hi = speaker.synthesize("नमस्ते दोस्त!")
    out_en = speaker.synthesize("Hello friend!")
    assert out_hi == fake_wav and out_en == fake_wav
    assert calls[0]["voice"].language_code == "hi-IN"
    assert calls[0]["voice"].name == "hi-IN-Chirp3-HD-Aoede"
    assert calls[1]["voice"].language_code == "en-IN"
    assert calls[1]["voice"].name == "en-IN-Chirp3-HD-Aoede"
    assert '<break time="220ms"/>' in build_ssml("नमस्ते! कैसे हो?")
    envelope = compute_amplitude_envelope(fake_wav, step_ms=40)
    assert len(envelope) >= 2 and max(envelope) > 0.0
