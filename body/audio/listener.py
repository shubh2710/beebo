"""Live voice listening: wake word "beebo" (English and Hindi), then a question to BRAIN.

Runs on its own background thread, so listening never blocks the eye loop.

Log tags (search the console for these to check that BEEBO is listening):
  [LISTEN] on / off / disabled       microphone state
  [HEARD]  "..."                     every phrase recognized, wake word or not
  [WAKE]   ...                       the wake word was heard; BEEBO is ready for a question
  [CHAT]   ...                       question sent to BRAIN and BRAIN's answer
  [SEE]    ...                       BRAIN asked for a photo and it was sent
  [SAY]    ...                       what BEEBO spoke aloud
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Protocol

from body.audio.microphone import (
    BLOCK_SECONDS,
    Microphone,
    PhraseSegmenter,
    block_level,
    calibrate_threshold,
)
from body.audio.recognizer import GoogleSpeechToText
from body.audio.speaker import Speaker
from body.communication.board import ReactionBoard
from body.communication.brain_client import ChatResult, LookStatus
from shared.constants import ACTION_CAPTURE_IMAGE
from shared.schemas.reaction import Expression, Reaction

logger = logging.getLogger(__name__)

_DEFAULT_ALIASES = ("beebo", "bibo", "bebo", "बीबो", "बीबू")
_STOP_CHECK_SECONDS = 0.5
_CALIBRATION_BLOCKS = 10  # about 1 second of room noise
_FOLLOW_UP_SECONDS = 8.0
_LOG_TEXT_CHARS = 120


class ChatBrain(Protocol):
    def chat(
        self, text: str, jpeg: bytes | None = None, allow_capture: bool = True
    ) -> ChatResult: ...


class PhraseSource(Protocol):
    """Turns one finished phrase into text; the real one uses Google's web recognizer."""

    def transcribe(self, pcm: bytes) -> str: ...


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
    """Hears phrases, wakes on 'beebo', asks BRAIN, and speaks the answer."""

    def __init__(
        self,
        brain: ChatBrain,
        board: ReactionBoard,
        speaker: Speaker | None,
        capture_jpeg: Callable[[], bytes | None],
        camera_ready: Callable[[], bool],
        wake_word: str = "beebo",
        language: str = "en-IN",
        mic_device: str = "",
        follow_up_seconds: float = _FOLLOW_UP_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._brain = brain
        self._board = board
        self._speaker = speaker
        self._capture_jpeg = capture_jpeg
        self._camera_ready = camera_ready
        self._wake_word = wake_word
        self._language = language
        self._mic_device = mic_device
        self._follow_up_seconds = follow_up_seconds
        self._clock = clock
        self._follow_until = 0.0

    def handle_transcript(self, transcript: str) -> bool:
        """Process one recognized phrase. Returns True if BEEBO took it as a request."""

        text = transcript.strip()
        if not text:
            return False
        logger.info('[HEARD] "%s"', text)

        activated, message = extract_after_wake_word(text, self._wake_word)
        if activated:
            logger.info("[WAKE] heard '%s'; BEEBO is ready for your question", self._wake_word)
            self._board.publish(Reaction(expression=Expression.CURIOUS, reason="Listening."))
        elif self._clock() < self._follow_until:
            message = text  # still in the window after a wake word: this is the question
        else:
            return False

        if not message:
            self._follow_until = self._clock() + self._follow_up_seconds
            return True
        self._ask(message)
        self._follow_until = self._clock() + self._follow_up_seconds
        return True

    def _ask(self, message: str) -> None:
        logger.info('[CHAT] you: "%s"', message)
        has_camera = self._camera_ready()
        result = self._brain.chat(message, allow_capture=has_camera)

        if result.status is LookStatus.OK and result.requested_action is not None:
            jpeg = None
            if result.requested_action == ACTION_CAPTURE_IMAGE and has_camera:
                jpeg = self._capture_jpeg()
            if jpeg is not None:
                logger.info("[SEE] BRAIN asked for a photo; sending it (%d KB)", len(jpeg) // 1024)
            else:
                logger.info("[SEE] no photo available; answering without one")
            result = self._brain.chat(message, jpeg, allow_capture=False)

        if result.status is not LookStatus.OK or not result.reply:
            logger.warning("[CHAT] no answer: %s", result.error or result.status.value)
            return

        if result.reaction is not None:
            self._board.publish(result.reaction)
        logger.info('[CHAT] BEEBO: "%s"', result.reply)
        self._say(result.reply)

    def _say(self, text: str) -> None:
        if self._speaker is None:
            logger.info("[SAY] speech is off; reply shown in the log only")
            return
        if self._speaker.say(text):
            logger.info('[SAY] "%s"', text[:_LOG_TEXT_CHARS])
        else:
            logger.info("[SAY] speech busy or unavailable; skipped")

    def run(self, stop: threading.Event, source: PhraseSource | None = None) -> None:
        """Listen until `stop` is set. `source` is injected in tests."""

        mic = Microphone(self._mic_device)
        try:
            with mic:
                recognizer = source or GoogleSpeechToText(self._language, mic.sample_rate)
                levels = []
                for _ in range(_CALIBRATION_BLOCKS):
                    block = mic.read(timeout=BLOCK_SECONDS * 3)
                    if block is not None:
                        levels.append(block_level(block))
                segmenter = PhraseSegmenter(calibrate_threshold(levels), BLOCK_SECONDS)
                mic.drain()

                self._board.set_listening(True)
                logger.info(
                    "[LISTEN] on: say '%s' to talk to BEEBO (language %s)",
                    self._wake_word,
                    self._language,
                )
                try:
                    while not stop.is_set():
                        block = mic.read(timeout=_STOP_CHECK_SECONDS)
                        if block is None:
                            continue
                        if self._is_speaking():
                            # Do not hear BEEBO's own voice.
                            mic.drain()
                            continue
                        pcm = segmenter.feed(block)
                        if pcm is None:
                            continue
                        transcript = recognizer.transcribe(pcm)
                        if transcript:
                            self.handle_transcript(transcript)
                finally:
                    self._board.set_listening(False)
                    logger.info("[LISTEN] off")
        except Exception as exc:
            logger.warning("[LISTEN] off: microphone or speech recognition failed: %s", exc)

    def _is_speaking(self) -> bool:
        return bool(getattr(self._speaker, "speaking", False))
