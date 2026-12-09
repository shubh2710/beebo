"""Text-to-speech for English & Hindi (female, childish, emoji-free).

- English: operating system's own voice through a child process (zero network latency):
  Windows: System.Speech via PowerShell (SSML with higher pitch + female/child hint).
  Linux / Raspberry Pi OS: espeak-ng, espeak or spd-say (sudo apt install espeak-ng).
- Hindi (Devanagari): uses gTTS + pygame.mixer in a background thread so Hindi speaks clearly
  even on Windows machines without a Hindi SAPI5 voice pack; falls back to OS TTS if offline.

Speech never blocks the eye animation loop.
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
from collections.abc import Callable
from typing import Protocol

logger = logging.getLogger(__name__)

# (text, rate -10..10) -> (command line, extra environment variables)
Backend = Callable[[str, int], tuple[list[str], dict[str, str]]]

_TEXT_VAR = "BEEBO_SAY_TEXT"
_WORDS_PER_MINUTE = 175
_WPM_PER_STEP = 15
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")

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


class Speaker(Protocol):
    def say(self, text: str) -> bool: ...

    def close(self) -> None: ...


def _windows(exe: str) -> Backend:
    def build(text: str, rate: int) -> tuple[list[str], dict[str, str]]:
        # Text travels in an environment variable and is XML-escaped inside PowerShell,
        # so quotes or characters in model output cannot inject commands or break SSML.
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


class GttsSpeaker:
    """Speaks Hindi (and any language) via gTTS + pygame.mixer on a background thread."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._mixer_ready = False

    @property
    def speaking(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def say(self, text: str, lang: str = "hi") -> bool:
        cleaned = clean_for_speech(text)
        if not cleaned or self.speaking:
            return False
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._play, args=(cleaned, lang), name="beebo-gtts", daemon=True
        )
        self._thread.start()
        return True

    def _play(self, text: str, lang: str) -> None:
        try:
            import pygame
            from gtts import gTTS
        except ImportError as exc:
            logger.warning("Hindi TTS unavailable (install gTTS and pygame-ce): %s", exc)
            return

        buf = io.BytesIO()
        try:
            gTTS(text=text, lang=lang, tld="co.in").write_to_fp(buf)
            buf.seek(0)
        except Exception as exc:
            logger.warning("Hindi TTS (gTTS) failed (check internet/VPN): %s", exc)
            return

        try:
            if not self._mixer_ready or not pygame.mixer.get_init():
                pygame.mixer.init()
                self._mixer_ready = True
            pygame.mixer.music.load(buf, "mp3")
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy() and not self._stop.is_set():
                time.sleep(0.05)
            if self._stop.is_set():
                pygame.mixer.music.stop()
        except Exception as exc:
            logger.warning("Hindi audio playback failed: %s", exc)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


class SystemSpeaker:
    """Speaks one thing at a time. Uses gTTS for Hindi when available, OS voice otherwise."""

    def __init__(
        self,
        backend: Backend,
        rate: int = 0,
        hindi_speaker: GttsSpeaker | None = None,
    ) -> None:
        self._backend = backend
        self._rate = rate
        self._hindi_speaker = hindi_speaker
        self._process: subprocess.Popen[bytes] | None = None
        self._broken = False

    @property
    def speaking(self) -> bool:
        proc_busy = self._process is not None and self._process.poll() is None
        hindi_busy = self._hindi_speaker is not None and self._hindi_speaker.speaking
        return proc_busy or hindi_busy

    def say(self, text: str) -> bool:
        cleaned = clean_for_speech(text)
        if not cleaned or self._broken or self.speaking:
            return False

        if is_hindi(cleaned) and self._hindi_speaker is not None:
            return self._hindi_speaker.say(cleaned, lang="hi")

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
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
        if self._hindi_speaker is not None:
            self._hindi_speaker.close()


def create_speaker(rate: int = 0) -> SystemSpeaker | None:
    """A speaker for this machine, or None (with a hint in the log) when there is no voice."""

    backend = pick_backend()
    if backend is None:
        logger.warning(
            "no text-to-speech found; BEEBO will stay quiet. On Raspberry Pi OS run: "
            "sudo apt install espeak-ng"
        )
        return None
    hindi_speaker: GttsSpeaker | None = None
    try:
        import gtts  # noqa: F401

        hindi_speaker = GttsSpeaker()
    except ImportError:
        logger.info("gTTS not installed; Hindi speech will use the OS voice")
    return SystemSpeaker(backend, rate, hindi_speaker=hindi_speaker)
