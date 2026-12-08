"""Background loop: look through the camera, ask BRAIN, post the reaction to the board."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from body.audio.talker import Talker
from body.camera.capture import CameraError, FrameSource
from body.camera.frames import FrameChangeDetector, encode_jpeg
from body.communication.board import ReactionBoard
from body.communication.brain_client import LookResult, LookStatus
from shared.schemas.health import HealthResponse

logger = logging.getLogger(__name__)

MAX_BACKOFF_SECONDS = 30.0


class Brain(Protocol):
    def health(self) -> HealthResponse | None: ...

    def analyze(self, jpeg: bytes) -> LookResult: ...


@dataclass(frozen=True)
class LookSettings:
    interval_seconds: float
    max_idle_seconds: float
    change_threshold: float
    upload_max_width: int
    jpeg_quality: int


class LookWorker:
    """Runs in its own thread so opening the camera, reading frames and slow AI calls never
    block the eyes. Owns the camera: opens it in run() and closes it on the way out."""

    def __init__(
        self,
        brain: Brain,
        board: ReactionBoard,
        settings: LookSettings,
        open_camera: Callable[[], FrameSource] | None = None,
        clock: Callable[[], float] = time.monotonic,
        talker: Talker | None = None,
    ) -> None:
        self._brain = brain
        self._talker = talker
        self._open_camera = open_camera
        self._camera: FrameSource | None = None
        self._board = board
        self._settings = settings
        self._clock = clock
        self._detector = FrameChangeDetector(settings.change_threshold)
        self._last_sent: float | None = None
        self._failures = 0
        self._reported_offline = False
        self._jpeg_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None

    def latest_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._latest_jpeg

    def run(self, stop: threading.Event) -> None:
        self.start_camera()
        try:
            while not stop.is_set():
                try:
                    self.step()
                except Exception:
                    logger.exception("look step failed")
                    self._failures += 1
                stop.wait(self.next_delay())
        finally:
            if self._camera is not None:
                self._camera.close()

    def start_camera(self) -> None:
        if self._open_camera is None:
            logger.info("camera disabled; BEEBO will only check that BRAIN is reachable")
            return
        started = time.monotonic()
        try:
            self._camera = self._open_camera()
        except CameraError as exc:
            logger.error("%s Continuing without the camera.", exc)
            return
        logger.info("camera ready", extra={"open_seconds": round(time.monotonic() - started, 1)})

    def next_delay(self) -> float:
        """Normal interval, doubled per consecutive failure up to MAX_BACKOFF_SECONDS."""

        if self._failures == 0:
            return self._settings.interval_seconds
        backoff = self._settings.interval_seconds * (2 ** min(self._failures, 6))
        return min(MAX_BACKOFF_SECONDS, backoff)

    def step(self) -> None:
        if self._camera is None:
            self._check_health()
            return

        frame = self._camera.read()
        if frame is None:
            logger.warning("camera returned no frame")
            self._failures += 1
            return

        now = self._clock()
        idle_too_long = (
            self._last_sent is None or now - self._last_sent >= self._settings.max_idle_seconds
        )
        if not self._detector.changed(frame) and not idle_too_long:
            return

        jpeg = encode_jpeg(frame, self._settings.upload_max_width, self._settings.jpeg_quality)
        with self._jpeg_lock:
            self._latest_jpeg = jpeg
        result = self._brain.analyze(jpeg)
        self._handle(result)
        if result.status is LookStatus.OK:
            self._detector.accept(frame)
            self._last_sent = now

    def _handle(self, result: LookResult) -> None:
        if result.status is LookStatus.OK and result.reaction is not None:
            self._failures = 0
            self._set_online(True)
            self._board.publish(result.reaction)
            saw = result.observation.description if result.observation else "(nothing)"
            logger.info(
                "saw: %s | reaction: %s (%s)",
                saw,
                result.reaction.expression.value,
                result.reaction.reason,
                extra={
                    "expression": result.reaction.expression.value,
                    "reason": result.reaction.reason,
                    "processing_time_ms": result.processing_time_ms,
                },
            )
            if self._talker is not None and result.observation is not None:
                self._talker.maybe_say(result.observation, result.reaction)
        elif result.status is LookStatus.BUSY:
            logger.debug("BRAIN busy; will look again later")
        elif result.status is LookStatus.OFFLINE:
            self._failures += 1
            self._set_online(False)
        else:
            self._failures += 1
            self._set_online(True)
            logger.warning("look failed: %s", result.error, extra={"error": result.error})

    def _check_health(self) -> None:
        health = self._brain.health()
        self._set_online(health is not None)
        self._failures = 0 if health is not None else self._failures + 1

    def _set_online(self, online: bool) -> None:
        self._board.set_online(online)
        if not online and not self._reported_offline:
            logger.warning("BRAIN is unreachable; eyes will look sleepy until it is back")
        elif online and self._reported_offline:
            logger.info("BRAIN is reachable again")
        self._reported_offline = not online
