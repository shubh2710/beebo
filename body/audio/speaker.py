"""Text-to-speech through the operating system's own voice (female, childish, English + Hindi).

Windows: System.Speech through PowerShell (SSML with higher pitch + female/child hint).
Linux / Raspberry Pi OS: espeak-ng, espeak or spd-say (sudo apt install espeak-ng).
Speech runs in a child process, so saying something never blocks the eye loop.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from typing import Protocol

logger = logging.getLogger(__name__)

# (text, rate -10..10) -> (command line, extra environment variables)
Backend = Callable[[str, int], tuple[list[str], dict[str, str]]]

_TEXT_VAR = "BEEBO_SAY_TEXT"
_WORDS_PER_MINUTE = 175
_WPM_PER_STEP = 15
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def is_hindi(text: str) -> bool:
    return bool(_DEVANAGARI.search(text))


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
            exe, "-w", "-t", "child_female", "-l", lang,
            "-p", "40", "-r", str(rate * 10), "--", text,
        ]
        return cmd, {}

    return build


def pick_backend(
    platform: str = sys.platform,
    which: Callable[[str], str | None] = shutil.which,
) -> Backend | None:
    """Find a usable voice on this machine, or None."""

    if platform == "win32":
        exe = which("powershell") or which("powershell.exe")
        return _windows(exe) if exe else None
    if platform.startswith("linux"):
        for name, factory in (("espeak-ng", _espeak), ("espeak", _espeak), ("spd-say", _spd_say)):
            exe = which(name)
            if exe:
                return factory(exe)
    return None


class SystemSpeaker:
    """Speaks one thing at a time. `say` returns False instead of queueing when busy."""

    def __init__(self, backend: Backend, rate: int = 0) -> None:
        self._backend = backend
        self._rate = rate
        self._process: subprocess.Popen[bytes] | None = None
        self._broken = False

    @property
    def speaking(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def say(self, text: str) -> bool:
        if self._broken or self.speaking:
            return False
        command, extra_env = self._backend(text, self._rate)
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


def create_speaker(rate: int = 0) -> SystemSpeaker | None:
    """A speaker for this machine, or None (with a hint in the log) when there is no voice."""

    backend = pick_backend()
    if backend is None:
        logger.warning(
            "no text-to-speech found; BEEBO will stay quiet. On Raspberry Pi OS run: "
            "sudo apt install espeak-ng"
        )
        return None
    return SystemSpeaker(backend, rate)
