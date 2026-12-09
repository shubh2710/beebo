"""Unified natural Text-to-Speech via Google Cloud TTS (Chirp 3: HD) for BOTH Hindi & English.

Uses the same voice persona (`hi-IN-Chirp3-HD-Aoede` / `en-IN-Chirp3-HD-Aoede`) across
Hindi and English so BEEBO always sounds like one consistent, natural voice.

Audio is synthesized as 24 kHz LINEAR16 WAV so playback via `pygame.mixer` works on both
Windows and Raspberry Pi AND provides real-time audio amplitude for lip-sync mouth animation.
Falls back gracefully to the local OS voice (`System.Speech` / `espeak-ng`) if Google Cloud
credentials are not configured or offline.
"""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Callable
from typing import Any, Protocol
from xml.sax.saxutils import escape as xml_escape

import numpy as np

from body.state.store import InteractionState, LogStatus, RobotStateStore

logger = logging.getLogger(__name__)

# (text, rate -10..10) -> (command line, extra environment variables)
Backend = Callable[[str, int], tuple[list[str], dict[str, str]]]

_TEXT_VAR = "BEEBO_SAY_TEXT"
_WORDS_PER_MINUTE = 175
_WPM_PER_STEP = 15
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_SENTENCE_BREAK = re.compile(r"([.!?।])\s+")

# Strips Unicode emojis, pictographs, dingbats, variation selectors, ZWJ, and markdown symbols.
_EMOJI_AND_MARKUP = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "\U0001F1E0-\U0001F1FF"
    r"*_`#~"
    "]+",
    flags=re.UNICODE,
)


def is_hindi(text: str) -> bool:
    return bool(_DEVANAGARI.search(text))


def clean_for_speech(text: str) -> str:
    """Remove emojis and markdown symbols so TTS never chokes or reads them aloud."""

    cleaned = _EMOJI_AND_MARKUP.sub(" ", text)
    return " ".join(cleaned.split()).strip()


def build_ssml(text: str) -> str:
    """Wrap text in SSML with gentle breathing pauses after sentence punctuation."""

    escaped = xml_escape(text)
    spaced = _SENTENCE_BREAK.sub(r'\1 <break time="220ms"/> ', escaped)
    return f"<speak>{spaced}</speak>"


def compute_amplitude_envelope(wav_bytes: bytes, step_ms: int = 40) -> list[float]:
    """Extract normalized 0..1 RMS amplitude chunks from a 16-bit PCM WAV for lip-sync."""

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
    except Exception:
        return []
    if not frames or rate <= 0:
        return []
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    chunk = max(1, int(rate * step_ms / 1000))
    levels: list[float] = []
    for i in range(0, samples.size, chunk):
        seg = samples[i : i + chunk]
        rms = float(np.sqrt(np.mean(seg * seg)))
        levels.append(min(1.0, rms / 9000.0))
    return levels


class Speaker(Protocol):
    def say(self, text: str) -> bool: ...

    def close(self) -> None: ...


def _windows(exe: str) -> Backend:
    def build(text: str, rate: int) -> tuple[list[str], dict[str, str]]:
        lang = "hi-IN" if is_hindi(text) else "en-US"
        voice_select = (
            "$hi = $s.GetInstalledVoices() | "
            "Where-Object { $_.VoiceInfo.Culture.Name -like 'hi*' } "
            "| Select-Object -First 1; "
            "if ($hi) { $s.SelectVoice($hi.VoiceInfo.Name) } "
            "else { $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female, "
            "[System.Speech.Synthesis.VoiceAge]::Child) }"
            if is_hindi(text)
            else "$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female, "
            "[System.Speech.Synthesis.VoiceAge]::Child)"
        )
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {rate}; "
            f"{voice_select}; "
            f"$t = [System.Security.SecurityElement]::Escape($env:{_TEXT_VAR}); "
            f'$ssml = "<speak version=\'1.0\' xml:lang=\'{lang}\'>'
            '<prosody pitch=\'+25%\'>" + $t + "</prosody></speak>"; '
            "$s.SpeakSsml($ssml)"
        )
        return [exe, "-NoProfile", "-NonInteractive", "-Command", script], {_TEXT_VAR: text}

    return build


def _espeak(exe: str) -> Backend:
    def build(text: str, rate: int) -> tuple[list[str], dict[str, str]]:
        wpm = _WORDS_PER_MINUTE + rate * _WPM_PER_STEP
        voice = "hi+f4" if is_hindi(text) else "en+f4"
        return [exe, "-v", voice, "-p", "78", "-s", str(wpm), "--", text], {}

    return build


def _spd_say(exe: str) -> Backend:
    def build(text: str, rate: int) -> tuple[list[str], dict[str, str]]:
        lang = "hi" if is_hindi(text) else "en"
        cmd = [
            exe,
            "-w",
            "-t",
            "child_female",
            "-l",
            lang,
            "-p",
            "40",
            "-r",
            str(rate * 10),
            "--",
            text,
        ]
        return cmd, {}

    return build


def pick_backend(
    platform: str = sys.platform,
    which: Callable[[str], str | None] = shutil.which,
) -> Backend | None:
    """Find a usable local OS voice on this machine, or None."""

    if platform == "win32":
        exe = which("powershell") or which("powershell.exe")
        return _windows(exe) if exe else None
    if platform.startswith("linux"):
        for name, factory in (("espeak-ng", _espeak), ("espeak", _espeak), ("spd-say", _spd_say)):
            exe = which(name)
            if exe:
                return factory(exe)
    return None


class GoogleCloudSpeaker:
    """Unified Google Cloud TTS speaker for both Hindi and English (Chirp 3: HD / Neural2).

    Runs synthesis and playback on a background thread so it never blocks the UI loop,
    and streams real-time audio amplitude to `RobotStateStore` for mouth lip-sync.
    """

    def __init__(
        self,
        voice_hi: str = "hi-IN-Chirp3-HD-Aoede",
        voice_en: str = "en-IN-Chirp3-HD-Aoede",
        speaking_rate: float = 0.95,
        sample_rate_hz: int = 24000,
        credentials_path: str = "",
        fallback: Speaker | None = None,
        store: RobotStateStore | None = None,
        tts_client: Any | None = None,
    ) -> None:
        self._voice_hi = voice_hi
        self._voice_en = voice_en
        self._speaking_rate = speaking_rate
        self._sample_rate_hz = sample_rate_hz
        self._fallback = fallback
        self._store = store
        self._tts_client = tts_client
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._mixer_ready = False

        if credentials_path.strip():
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path.strip()

    @property
    def speaking(self) -> bool:
        thread_busy = self._thread is not None and self._thread.is_alive()
        fallback_busy = bool(getattr(self._fallback, "speaking", False))
        return thread_busy or fallback_busy

    def _get_client(self) -> Any:
        if self._tts_client is not None:
            return self._tts_client
        from google.cloud import texttospeech

        self._tts_client = texttospeech.TextToSpeechClient()
        return self._tts_client

    def synthesize(self, text: str) -> bytes:
        """Synthesize natural Hindi or English LINEAR16 WAV audio via Google Cloud TTS."""

        from google.cloud import texttospeech

        client = self._get_client()
        hindi = is_hindi(text)
        lang_code = "hi-IN" if hindi else "en-IN"
        voice_name = self._voice_hi if hindi else self._voice_en
        is_chirp = "chirp" in voice_name.lower()

        voice = texttospeech.VoiceSelectionParams(language_code=lang_code, name=voice_name)
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,
            speaking_rate=self._speaking_rate,
            sample_rate_hertz=self._sample_rate_hz,
        )

        # Chirp 3: HD handles natural phrasing from plain text punctuation; Neural2 supports SSML.
        synthesis_input = (
            texttospeech.SynthesisInput(text=text)
            if is_chirp
            else texttospeech.SynthesisInput(ssml=build_ssml(text))
        )
        try:
            response = client.synthesize_speech(
                input=synthesis_input, voice=voice, audio_config=audio_config
            )
        except Exception:
            if is_chirp:
                raise
            # Retry with plain text if SSML is rejected by a voice.
            response = client.synthesize_speech(
                input=texttospeech.SynthesisInput(text=text),
                voice=voice,
                audio_config=audio_config,
            )
        return bytes(response.audio_content)

    def say(self, text: str) -> bool:
        cleaned = clean_for_speech(text)
        if not cleaned or self.speaking:
            return False
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_speech, args=(cleaned,), name="beebo-gcp-tts", daemon=True
        )
        self._thread.start()
        return True

    def _run_speech(self, text: str) -> None:
        started = time.perf_counter()
        if self._store is not None:
            self._store.set_state(InteractionState.TTS_GENERATING, "Synthesizing natural voice...")
            self._store.update_voice(tts_status="Generating audio...")

        try:
            wav_bytes = self.synthesize(text)
        except Exception as exc:
            logger.warning(
                "Google Cloud TTS failed (%s); check GOOGLE_APPLICATION_CREDENTIALS", exc
            )
            if self._store is not None:
                self._store.add_log(
                    "TTS", f"Google Cloud TTS failed: {exc}", status=LogStatus.ERROR
                )
                self._store.update_voice(tts_status="Fallback OS voice")
            if self._fallback is not None:
                self._fallback.say(text)
            elif self._store is not None:
                self._store.set_state(InteractionState.IDLE, "Waiting for wake word")
            return

        gen_ms = int((time.perf_counter() - started) * 1000)
        envelope = compute_amplitude_envelope(wav_bytes, step_ms=40)
        if self._store is not None:
            self._store.set_state(
                InteractionState.SPEAKING,
                "Speaking response",
                log_status=LogStatus.INFO,
                duration_ms=gen_ms,
            )
            self._store.update_voice(tts_status="Playing audio", response_status="Speaking")

        self._play_wav(wav_bytes, envelope)

        if self._store is not None:
            self._store.push_audio_level(0.0)
            self._store.update_voice(tts_status="Completed", response_status="Ready")
            self._store.set_state(
                InteractionState.COMPLETED, "Voice playback completed", log_status=LogStatus.SUCCESS
            )
            self._store.set_state(InteractionState.IDLE, "Waiting for wake word")

    def _play_wav(self, wav_bytes: bytes, envelope: list[float]) -> None:
        try:
            import pygame

            if not self._mixer_ready or not pygame.mixer.get_init():
                pygame.mixer.init(frequency=self._sample_rate_hz, size=-16, channels=1)
                self._mixer_ready = True
            sound = pygame.mixer.Sound(file=io.BytesIO(wav_bytes))
            channel = sound.play()
            idx = 0
            while channel is not None and channel.get_busy() and not self._stop.is_set():
                if self._store is not None:
                    level = envelope[idx] if idx < len(envelope) else 0.25
                    self._store.push_audio_level(level)
                idx += 1
                time.sleep(0.04)
            if self._stop.is_set() and channel is not None:
                channel.stop()
        except Exception as exc:
            logger.warning("Audio playback failed: %s", exc)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._fallback is not None:
            self._fallback.close()


class SystemSpeaker:
    """Local OS voice fallback (child process). Never blocks the UI loop."""

    def __init__(self, backend: Backend, rate: int = 0) -> None:
        self._backend = backend
        self._rate = rate
        self._process: subprocess.Popen[bytes] | None = None
        self._broken = False

    @property
    def speaking(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def say(self, text: str) -> bool:
        cleaned = clean_for_speech(text)
        if not cleaned or self._broken or self.speaking:
            return False
        command, extra_env = self._backend(cleaned, self._rate)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._process = subprocess.Popen(
                command,
                env={**os.environ, **extra_env},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
        except OSError as exc:
            self._broken = True
            logger.warning("speech disabled: %s", exc)
            return False
        return True

    def close(self) -> None:
        if self.speaking and self._process is not None:
            self._process.terminate()


def create_speaker(
    rate: int = 0,
    *,
    provider: str = "google_cloud",
    voice_hi: str = "hi-IN-Chirp3-HD-Aoede",
    voice_en: str = "en-IN-Chirp3-HD-Aoede",
    speaking_rate: float = 0.95,
    credentials_path: str = "",
    store: RobotStateStore | None = None,
) -> Speaker | None:
    """Create the unified Google Cloud TTS speaker (with OS fallback) or OS-only speaker."""

    backend = pick_backend()
    fallback: SystemSpeaker | None = SystemSpeaker(backend, rate) if backend is not None else None

    if provider.strip().lower() == "google_cloud":
        creds = credentials_path.strip() or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
        if creds:
            try:
                from google.cloud import texttospeech  # noqa: F401

                logger.info(
                    "Google Cloud TTS enabled (hi=%s, en=%s, rate=%.2f)",
                    voice_hi,
                    voice_en,
                    speaking_rate,
                )
                return GoogleCloudSpeaker(
                    voice_hi=voice_hi,
                    voice_en=voice_en,
                    speaking_rate=speaking_rate,
                    credentials_path=creds,
                    fallback=fallback,
                    store=store,
                )
            except ImportError:
                logger.warning(
                    "google-cloud-texttospeech not installed; falling back to OS voice"
                )
        else:
            logger.warning(
                "GOOGLE_APPLICATION_CREDENTIALS not set; using local OS voice until configured"
            )

    if fallback is None:
        logger.warning(
            "no text-to-speech found; BEEBO will stay quiet. On Raspberry Pi OS run: "
            "sudo apt install espeak-ng"
        )
    return fallback
