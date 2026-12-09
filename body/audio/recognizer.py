"""Speech-to-text for one finished phrase, using Google's free web recognizer.

Supports single language codes (e.g. `en-IN`, `hi-IN`) AND bilingual shortcuts (`hi-en`,
`en-hi`, `hinglish`, or comma-separated `hi-IN,en-IN`) so Hindi and English both work.
Errors are logged and never retried automatically.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

_SAMPLE_WIDTH_BYTES = 2  # 16-bit samples

_LANGUAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "hi-en": ("hi-IN", "en-IN"),
    "en-hi": ("en-IN", "hi-IN"),
    "hi_en": ("hi-IN", "en-IN"),
    "en_hi": ("en-IN", "hi-IN"),
    "hi+en": ("hi-IN", "en-IN"),
    "en+hi": ("en-IN", "hi-IN"),
    "hinglish": ("hi-IN", "en-IN"),
    "hi": ("hi-IN",),
    "hindi": ("hi-IN",),
    "en": ("en-IN",),
    "english": ("en-IN",),
}


def parse_languages(language: str) -> list[str]:
    """Normalize a user language setting into one or more valid BCP-47 tags."""

    raw = (language or "").strip()
    if not raw:
        return ["en-IN"]
    lowered = raw.lower()
    if lowered in _LANGUAGE_ALIASES:
        return list(_LANGUAGE_ALIASES[lowered])

    result: list[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        mapped = _LANGUAGE_ALIASES.get(token.lower())
        if mapped:
            for lang in mapped:
                if lang not in result:
                    result.append(lang)
        elif token not in result:
            result.append(token)
    return result or ["en-IN"]


class GoogleSpeechToText:
    def __init__(self, language: str, sample_rate: int) -> None:
        import speech_recognition as sr  # lazy: optional dependency

        self._sr: Any = sr
        self._recognizer: Any = sr.Recognizer()
        self._languages = parse_languages(language)
        self._sample_rate = sample_rate

    @property
    def languages(self) -> list[str]:
        return list(self._languages)

    def transcribe(
        self,
        pcm: bytes,
        prefer: Callable[[str], bool] | None = None,
    ) -> str:
        """The words in one phrase, or "" when nothing was understood.

        When multiple languages are configured (e.g. `hi-en` -> `["hi-IN", "en-IN"]`),
        prefers the first transcript for which `prefer(text)` is True (e.g. wake word match),
        falling back to the first non-empty transcript.
        """

        audio = self._sr.AudioData(pcm, self._sample_rate, _SAMPLE_WIDTH_BYTES)
        first_non_empty = ""

        for lang in self._languages:
            try:
                text = str(self._recognizer.recognize_google(audio, language=lang)).strip()
            except self._sr.UnknownValueError:
                logger.debug("[LISTEN] stt(%s): <unrecognized>", lang)
                continue
            except self._sr.RequestError as exc:
                logger.warning(
                    "[LISTEN] speech service unreachable for %s (check internet or VPN): %s",
                    lang,
                    exc,
                )
                return first_non_empty

            logger.debug("[LISTEN] stt(%s): %r", lang, text)
            if not text:
                continue
            if not first_non_empty:
                first_non_empty = text
            if prefer is None or prefer(text):
                return text

        return first_non_empty
