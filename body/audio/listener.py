"""Live microphone listener with 'beebo' wake word (English & Hindi).

Runs on its own background thread so listening never blocks the Pygame eye loop.
Uses SpeechRecognition + PyAudio if installed; degrades gracefully if absent.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from typing import Protocol

from body.audio.speaker import Speaker
from body.communication.board import ReactionBoard
from body.communication.brain_client import ChatResult, LookStatus
from shared.schemas.reaction import Expression, Reaction

logger = logging.getLogger(__name__)

_DEFAULT_ALIASES = ("beebo", "bibo", "bebo", "बीबो", "बीबू")


class ChatBrain(Protocol):
    def chat(self, text: str, jpeg: bytes | None = None) -> ChatResult: ...


def extract_after_wake_word(transcript: str, wake_word: str = "beebo") -> tuple[bool, str]:
    """Return (activated, remainder_text) if the wake word appears in transcript."""

    cleaned = transcript.strip()
    if not cleaned:
        return False, ""
    aliases = {wake_word.strip().lower(), *_DEFAULT_ALIASES} - {""}
    joined = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    pattern = re.compile(rf"(?i)(?:^|[\s,!.?])(?:{joined})(?=$|[\s,!.?])")
    match = pattern.search(cleaned)
    if not match:
        return False, ""
    remainder = cleaned[match.end() :].lstrip(" ,!.?।").strip()
    return True, remainder


class VoiceListener:
    """Listens on the microphone, activates on 'beebo', sends frame + speech to BRAIN."""

    def __init__(
        self,
        brain: ChatBrain,
        board: ReactionBoard,
        speaker: Speaker | None,
        get_latest_jpeg: Callable[[], bytes | None],
        wake_word: str = "beebo",
        language: str = "en-IN",
    ) -> None:
        self._brain = brain
        self._board = board
        self._speaker = speaker
        self._get_latest_jpeg = get_latest_jpeg
        self._wake_word = wake_word
        self._language = language

    def handle_transcript(
        self, transcript: str, follow_up: Callable[[], str] | None = None
    ) -> bool:
        """Process one recognized phrase. Returns True if BEEBO responded."""

        activated, message = extract_after_wake_word(transcript, self._wake_word)
        if not activated:
            return False

        logger.info("wake word heard: %r", transcript)
        self._board.publish(Reaction(expression=Expression.CURIOUS, reason="Listening to user."))

        if not message and follow_up is not None:
            message = follow_up().strip()
        if not message:
            message = "Hello Beebo! What do you see?"

        jpeg = self._get_latest_jpeg()
        result = self._brain.chat(message, jpeg)
        if result.status is LookStatus.OK and result.reply:
            if result.reaction is not None:
                self._board.publish(result.reaction)
            logger.info("voice reply: %s", result.reply)
            if self._speaker is not None:
                self._speaker.say(result.reply)
            return True

        logger.warning("voice chat failed: %s", result.error)
        return False

    def run(self, stop: threading.Event) -> None:
        try:
            import speech_recognition as sr
        except ImportError:
            logger.warning(
                "voice listening disabled (install SpeechRecognition and PyAudio to enable)"
            )
            return

        recognizer = sr.Recognizer()
        try:
            mic = sr.Microphone()
        except Exception as exc:
            logger.warning("microphone unavailable; voice listening disabled: %s", exc)
            return

        with mic as source:
            try:
                recognizer.adjust_for_ambient_noise(source, duration=0.8)
            except Exception:
                pass
            logger.info(
                "listening for wake word '%s' (lang=%s)", self._wake_word, self._language
            )

            def _listen_once(timeout: float = 4.0, phrase_limit: float = 6.0) -> str:
                try:
                    audio = recognizer.listen(
                        source, timeout=timeout, phrase_time_limit=phrase_limit
                    )
                except sr.WaitTimeoutError:
                    return ""
                try:
                    return str(recognizer.recognize_google(audio, language=self._language))
                except sr.UnknownValueError:
                    return ""
                except sr.RequestError as exc:
                    logger.warning("speech recognition service error: %s", exc)
                    return ""

            while not stop.is_set():
                transcript = _listen_once(timeout=2.0, phrase_limit=6.0)
                if transcript and not stop.is_set():
                    self.handle_transcript(
                        transcript,
                        follow_up=lambda: _listen_once(timeout=5.0, phrase_limit=8.0),
                    )
