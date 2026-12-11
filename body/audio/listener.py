"""Live voice listening: wake word "beebo" (English and Hindi), then a question to BRAIN.

Runs on its own background thread, so listening never blocks the eye loop.

Log tags (search the console for these to check that BEEBO is listening):
  [LISTEN] on / off / disabled       microphone state
  [HEARD]  "..."                     every phrase recognized, wake word or not
  [WAKE]   ...                       the wake word was heard; BEEBO is ready for a question
  [CHAT]   ...                       question sent to BRAIN and BRAIN's answer
  [SEE]    ...                       BRAIN asked for a photo and it was sent
  [CMD]    ...                       BRAIN asked for a safe Raspberry Pi command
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
from body.audio.recognizer import GoogleSpeechToText, parse_languages
from body.audio.speaker import Speaker
from body.communication.board import ReactionBoard
from body.communication.brain_client import ChatResult, LookStatus
from body.hardware.manager import HardwareManager
from body.state.store import InteractionState, LogStatus, RobotStateStore
from body.system.commands import CommandResult
from shared.constants import (
    ACTION_CAPTURE_IMAGE,
    ACTION_MOVE_CAMERA,
    ACTION_MOVE_ROBOT,
    ACTION_READ_SENSORS,
    ACTION_RUN_COMMAND,
    ACTION_SCAN_OBSTACLES,
)
from shared.schemas.reaction import Expression, Reaction

logger = logging.getLogger(__name__)

# English & Hindi speech-to-text variants of "beebo".
_DEFAULT_ALIASES = (
    "beebo",
    "bibo",
    "bebo",
    "bbo",
    "beebu",
    "bibu",
    "बीबो",
    "बीबू",
    "बिबो",
    "बिबू",
    "बीभो",
    "बिवो",
    "वीबो",
    "बेबो",
    "पीबो",
    "हीबो",
)
_STOP_CHECK_SECONDS = 0.5
_CALIBRATION_BLOCKS = 10  # about 1 second of room noise
_FOLLOW_UP_SECONDS = 8.0
_LOG_TEXT_CHARS = 120


class ChatBrain(Protocol):
    def chat(
        self,
        text: str,
        jpeg: bytes | None = None,
        allow_capture: bool = True,
        allow_commands: bool = False,
        tool_result: str | None = None,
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
    pattern = re.compile(rf"(?i)(?:^|[\s,!.?।:;-])(?:{joined})(?=$|[\s,!.?।:;-])")
    match = pattern.search(cleaned)
    if not match:
        return False, ""
    remainder = cleaned[match.end() :].lstrip(" ,!.?।:;-").strip()
    return True, remainder


class VoiceListener:
    """Hears phrases, wakes on 'beebo' (English/Hindi), asks BRAIN, and speaks the answer."""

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
        run_command: Callable[[str], CommandResult] | None = None,
        commands_enabled: bool = False,
        store: RobotStateStore | None = None,
        hardware: HardwareManager | None = None,
        on_memory_saved: Callable[[str], None] | None = None,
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
        self._run_command = run_command
        self._commands_enabled = commands_enabled and run_command is not None
        self._store = store
        self._hardware = hardware
        self._on_memory_saved = on_memory_saved
        self._follow_until = 0.0

    def handle_transcript(self, transcript: str) -> bool:
        """Process one recognized phrase. Returns True if BEEBO took it as a request."""

        text = transcript.strip()
        if not text:
            return False
        logger.info('[HEARD] "%s"', text)
        if self._store is not None:
            self._store.update_voice(transcript=text, transcript_status="Heard")

        activated, message = extract_after_wake_word(text, self._wake_word)
        if activated:
            logger.info("[WAKE] heard '%s'; BEEBO is ready for your question", self._wake_word)
            self._board.publish(Reaction(expression=Expression.CURIOUS, reason="Listening."))
            if self._store is not None:
                self._store.set_state(
                    InteractionState.LISTENING,
                    f"Wake word '{self._wake_word}' detected",
                    log_status=LogStatus.SUCCESS,
                )
        elif self._clock() < self._follow_until:
            message = text  # still in the window after a wake word: this is the question
        else:
            return False

        if not message:
            self._follow_until = self._clock() + self._follow_up_seconds
            if self._store is not None:
                self._store.update_voice(transcript_status="Listening for question...")
            return True
        self._ask(message)
        self._follow_until = self._clock() + self._follow_up_seconds
        return True

    def _ask(self, message: str) -> None:
        logger.info('[CHAT] you: "%s"', message)
        if self._store is not None:
            self._store.update_voice(
                transcript=message,
                transcript_status="Finalized",
                response_status="Generating...",
            )
            self._store.set_state(InteractionState.PROCESSING, f"Sending to LLM: {message[:60]}")

        has_camera = self._camera_ready()
        result = self._brain.chat(
            message,
            allow_capture=has_camera,
            allow_commands=self._commands_enabled,
        )

        if result.status is LookStatus.OK and result.memory_saved:
            if self._store is not None:
                self._store.trigger_memory_pulse(result.memory_saved)
            if self._on_memory_saved is not None:
                self._on_memory_saved(result.memory_saved)

        if result.status is LookStatus.OK and result.requested_action is not None:
            result = self._handle_requested_action(message, result, has_camera)
            if result.status is LookStatus.OK and result.memory_saved:
                if self._store is not None:
                    self._store.trigger_memory_pulse(result.memory_saved)
                if self._on_memory_saved is not None:
                    self._on_memory_saved(result.memory_saved)

        if result.status is not LookStatus.OK or not result.reply:
            err = result.error or result.status.value
            logger.warning("[CHAT] no answer: %s", err)
            if self._store is not None:
                self._store.update_voice(response_status="Error")
                self._store.set_state(InteractionState.ERROR, f"Chat failed: {err}")
            return

        if result.reaction is not None:
            self._board.publish(result.reaction)
        logger.info('[CHAT] BEEBO: "%s"', result.reply)
        if self._store is not None:
            self._store.update_voice(response_text=result.reply, response_status="Ready")
            if result.observation is not None:
                self._store.update_camera(
                    status="Analysis Completed",
                    analysis_summary=result.observation.description,
                )
            self._store.add_log(
                "LLM",
                f"Response ready ({result.processing_time_ms}ms)",
                status=LogStatus.SUCCESS,
                duration_ms=result.processing_time_ms,
            )
        self._say(result.reply)

    def _handle_requested_action(
        self, message: str, result: ChatResult, has_camera: bool
    ) -> ChatResult:
        if result.requested_action == ACTION_CAPTURE_IMAGE:
            if self._store is not None:
                self._store.set_state(InteractionState.CAPTURING_IMAGE, "Capturing camera photo")
                self._store.update_camera(status="Capturing Image", trigger_flash=True)
            jpeg = self._capture_jpeg() if has_camera else None
            if jpeg is not None:
                logger.info("[SEE] BRAIN asked for a photo; sending it (%d KB)", len(jpeg) // 1024)
                if self._store is not None:
                    self._store.update_camera(status="Analyzing Image", last_jpeg=jpeg)
                    self._store.set_state(
                        InteractionState.ANALYZING_IMAGE, "Analyzing captured photo with Gemini"
                    )
            else:
                logger.info("[SEE] no photo available; answering without one")
                if self._store is not None:
                    self._store.update_camera(status="Camera Unavailable")
            return self._brain.chat(
                message, jpeg, allow_capture=False, allow_commands=False
            )

        if result.requested_action == ACTION_RUN_COMMAND:
            cmd = str(result.action_args.get("command", "")).strip()
            if self._store is not None:
                self._store.set_state(InteractionState.EXECUTING_AGENT, f"Running command: {cmd}")
            if self._run_command is not None and self._commands_enabled and cmd:
                outcome = self._run_command(cmd)
                tool_text = (
                    f"Command: {cmd}\nExit code: {outcome.exit_code}\nOutput:\n{outcome.output}"
                )
            else:
                tool_text = "Command execution is disabled on this device."
            logger.info("[CMD] sending command output back to BRAIN")
            return self._brain.chat(
                message,
                allow_capture=False,
                allow_commands=False,
                tool_result=tool_text,
            )

        if result.requested_action == ACTION_MOVE_ROBOT:
            direction = str(result.action_args.get("direction", "stop"))
            speed = int(result.action_args.get("speed", 65))
            duration_s = float(result.action_args.get("duration_s", 1.0))
            if self._store is not None:
                self._store.set_state(
                    InteractionState.EXECUTING_AGENT,
                    f"Driving 2WD motors: {direction} ({speed}%)",
                )
            tool_text = (
                self._hardware.move(direction, speed=speed, duration_s=duration_s)
                if self._hardware is not None
                else "Hardware manager not initialized."
            )
            logger.info("[HW] move_robot -> %s", tool_text)
            return self._brain.chat(
                message, allow_capture=False, allow_commands=False, tool_result=tool_text
            )

        if result.requested_action == ACTION_SCAN_OBSTACLES:
            mode = str(result.action_args.get("mode", "sweep"))
            angle = int(result.action_args.get("angle", 90))
            if self._store is not None:
                self._store.set_state(
                    InteractionState.READING_SENSORS, f"Ultrasonic scan ({mode})"
                )
            tool_text = (
                self._hardware.scan_obstacles(mode=mode, angle=angle)
                if self._hardware is not None
                else "Ultrasonic scanner not initialized."
            )
            logger.info("[HW] scan_obstacles -> %s", tool_text)
            return self._brain.chat(
                message, allow_capture=False, allow_commands=False, tool_result=tool_text
            )

        if result.requested_action == ACTION_READ_SENSORS:
            if self._store is not None:
                self._store.set_state(InteractionState.READING_SENSORS, "Reading robot sensors")
            tool_text = (
                self._hardware.read_all_sensors()
                if self._hardware is not None
                else "Robot sensors not initialized."
            )
            logger.info("[HW] read_sensors -> %s", tool_text)
            return self._brain.chat(
                message, allow_capture=False, allow_commands=False, tool_result=tool_text
            )

        if result.requested_action == ACTION_MOVE_CAMERA:
            pan = int(result.action_args.get("pan", 90))
            tilt = int(result.action_args.get("tilt", 90))
            if self._store is not None:
                self._store.set_state(
                    InteractionState.EXECUTING_AGENT,
                    f"Moving camera mount pan={pan} tilt={tilt}",
                )
            tool_text = (
                self._hardware.move_camera(pan=pan, tilt=tilt)
                if self._hardware is not None
                else "Camera servos not initialized."
            )
            logger.info("[HW] move_camera -> %s", tool_text)
            return self._brain.chat(
                message, allow_capture=False, allow_commands=False, tool_result=tool_text
            )

        logger.warning("[CHAT] unknown requested_action=%r", result.requested_action)
        return self._brain.chat(message, allow_capture=False, allow_commands=False)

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
                threshold = calibrate_threshold(levels)
                segmenter = PhraseSegmenter(threshold, BLOCK_SECONDS)
                mic.drain()

                langs = parse_languages(self._language)
                self._board.set_listening(True)
                if self._store is not None:
                    self._store.update_system(mic_ok=True)
                    self._store.add_log(
                        "MIC",
                        f"Microphone open (languages={','.join(langs)})",
                        status=LogStatus.SUCCESS,
                    )
                logger.info(
                    "[LISTEN] on: say '%s' (English/Hindi) to talk to BEEBO (languages=%s, "
                    "threshold=%.0f)",
                    self._wake_word,
                    ",".join(langs),
                    threshold,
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
                        if self._store is not None:
                            norm = min(1.0, block_level(block) / max(1500.0, threshold * 3.0))
                            self._store.push_audio_level(norm)
                        was_in_phrase = segmenter.in_phrase
                        pcm = segmenter.feed(block)
                        if self._store is not None and not was_in_phrase and segmenter.in_phrase:
                            self._store.set_state(InteractionState.LISTENING, "Capturing voice...")
                            self._store.update_voice(transcript_status="Listening...")
                        if pcm is None:
                            continue
                        if self._store is not None:
                            self._store.set_state(
                                InteractionState.TRANSCRIBING, "Transcribing user speech..."
                            )
                            self._store.update_voice(transcript_status="Transcribing...")
                        transcript = self._transcribe(recognizer, pcm)
                        if transcript:
                            handled = self.handle_transcript(transcript)
                            if not handled and self._store is not None:
                                self._store.set_state(
                                    InteractionState.IDLE, "Waiting for wake word"
                                )
                        elif self._store is not None:
                            self._store.set_state(InteractionState.IDLE, "Waiting for wake word")
                            self._store.update_voice(transcript_status="Waiting for wake word")
                finally:
                    self._board.set_listening(False)
                    if self._store is not None:
                        self._store.update_system(mic_ok=False)
                    logger.info("[LISTEN] off")
        except Exception as exc:
            if self._store is not None:
                self._store.update_system(mic_ok=False)
                self._store.add_log("MIC", f"Microphone error: {exc}", status=LogStatus.ERROR)
            logger.warning("[LISTEN] off: microphone or speech recognition failed: %s", exc)

    def _transcribe(self, recognizer: PhraseSource, pcm: bytes) -> str:
        if isinstance(recognizer, GoogleSpeechToText):
            return recognizer.transcribe(
                pcm,
                prefer=lambda text: extract_after_wake_word(text, self._wake_word)[0],
            )
        return recognizer.transcribe(pcm)

    def _is_speaking(self) -> bool:
        return bool(getattr(self._speaker, "speaking", False))
