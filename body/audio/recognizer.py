"""Speech-to-text for one finished phrase, using Google's free web recognizer.

Needs the SpeechRecognition package and internet access. Errors are logged and never
retried automatically, so a flaky or blocked network does not spam the logs.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_SAMPLE_WIDTH_BYTES = 2  # 16-bit samples


class GoogleSpeechToText:
    def __init__(self, language: str, sample_rate: int) -> None:
        import speech_recognition as sr  # lazy: optional dependency

        self._sr: Any = sr
        self._recognizer: Any = sr.Recognizer()
        self._language = language
        self._sample_rate = sample_rate

    def transcribe(self, pcm: bytes) -> str:
        """The words in one phrase, or "" when nothing was understood."""

        audio = self._sr.AudioData(pcm, self._sample_rate, _SAMPLE_WIDTH_BYTES)
        try:
            return str(self._recognizer.recognize_google(audio, language=self._language)).strip()
        except self._sr.UnknownValueError:
            return ""
        except self._sr.RequestError as exc:
            logger.warning(
                "[LISTEN] speech service unreachable (check internet or VPN): %s", exc
            )
            return ""
