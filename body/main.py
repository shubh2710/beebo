"""BEEBO BODY entry point. Run from the repository root: python -m body.main

The futuristic two-panel dashboard runs on the main thread (Pygame). Camera capture,
voice listening, Google Cloud TTS, and Raspberry Pi system telemetry run on background
daemon threads, so nothing ever freezes the UI loop.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from collections.abc import Callable

from body.app import run_eyes, run_headless
from body.audio.listener import VoiceListener
from body.audio.speaker import Speaker, create_speaker
from body.audio.talker import Talker
from body.camera.capture import FrameSource, OpenCvCamera
from body.communication.board import ReactionBoard
from body.communication.brain_client import BrainClient
from body.communication.worker import LookSettings, LookWorker
from body.config import BodySettings, get_settings
from body.hardware.manager import HardwareManager
from body.state.store import LogStatus, RobotStateStore
from body.system.commands import CommandRunner
from body.system.telemetry import SystemMonitor
from body.ui.controller import DashboardController
from shared.constants import APP_VERSION, SERVICE_BODY
from shared.logging_config import setup_logging

logger = logging.getLogger(__name__)

_WORKER_JOIN_SECONDS = 2.0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = get_settings()
    setup_logging(SERVICE_BODY, settings.log_level, settings.log_json)
    logger.info(
        "BEEBO BODY started",
        extra={
            "version": APP_VERSION,
            "brain_url": settings.brain_url,
            "log_level": settings.log_level,
        },
    )

    deadline = time.monotonic() + args.seconds if args.seconds > 0 else None
    board = ReactionBoard()
    store = RobotStateStore()
    stop = threading.Event()

    store.add_log("SYSTEM", f"BEEBO BODY v{APP_VERSION} started", status=LogStatus.INFO)

    monitor = SystemMonitor(store, interval_seconds=2.0)
    monitor_thread = threading.Thread(
        target=monitor.run, args=(stop,), name="system-monitor", daemon=True
    )
    monitor_thread.start()

    hardware = HardwareManager(store=store)
    hardware_thread = threading.Thread(
        target=hardware.run, args=(stop,), name="hardware-monitor", daemon=True
    )
    hardware_thread.start()

    brain = BrainClient(settings.brain_url, settings.request_timeout_seconds)
    controller = DashboardController(brain=brain, hardware=hardware, store=store)
    health = brain.health()
    if health is None:
        logger.warning("BRAIN is not reachable yet", extra={"brain_url": settings.brain_url})
        store.update_system(brain_online=False)
        store.add_log(
            "BRAIN", f"Waiting for BRAIN at {settings.brain_url}", status=LogStatus.WORKING
        )
    else:
        board.set_online(True)
        store.update_system(brain_online=True)
        store.add_log("BRAIN", f"Connected to BRAIN v{health.version}", status=LogStatus.SUCCESS)
        logger.info("BRAIN is reachable", extra={"brain_version": health.version})
        controller.refresh_memories()
        controller.refresh_files()

    speaker = _make_speaker(settings, store)
    store.update_system(speaker_ok=speaker is not None)
    talker = Talker(speaker, settings.speech_min_interval_seconds) if speaker is not None else None
    command_runner = CommandRunner(
        enabled=settings.commands_enabled,
        safe_mode=settings.commands_safe_mode,
        timeout_seconds=settings.command_timeout_seconds,
    )
    worker = LookWorker(
        brain,
        board,
        _look_settings(settings),
        _camera_opener(settings),
        talker=talker,
        store=store,
    )
    thread = threading.Thread(target=worker.run, args=(stop,), name="look-worker", daemon=True)
    thread.start()

    voice_thread: threading.Thread | None = None
    if settings.listen_enabled:
        listener = VoiceListener(
            brain=brain,
            board=board,
            speaker=speaker,
            capture_jpeg=worker.capture_jpeg,
            camera_ready=worker.camera_ready,
            wake_word=settings.wake_word,
            language=settings.listen_language,
            mic_device=settings.mic_device,
            run_command=command_runner.run,
            commands_enabled=command_runner.enabled,
            store=store,
            hardware=hardware,
            on_memory_saved=lambda _fact: controller.refresh_memories(),
        )
        voice_thread = threading.Thread(
            target=listener.run, args=(stop,), name="voice-listener", daemon=True
        )
        voice_thread.start()
        logger.info("voice listening starting; say '%s' to talk", settings.wake_word)
    else:
        logger.info("voice listening disabled (BEEBO_BODY_LISTEN_ENABLED=false)")

    try:
        _run_front(settings, board, stop, deadline, speaker, store, controller)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        thread.join(_WORKER_JOIN_SECONDS)
        if voice_thread is not None:
            voice_thread.join(_WORKER_JOIN_SECONDS)
        monitor_thread.join(1.0)
        hardware_thread.join(1.0)
        hardware.close()
        if talker is not None:
            talker.close()
        # A worker stuck opening the camera or in a long BRAIN request still uses the client;
        # the daemon thread ends with the process.
        if not thread.is_alive():
            brain.close()
        logger.info("BEEBO BODY stopped")
    return 0


def _run_front(
    settings: BodySettings,
    board: ReactionBoard,
    stop: threading.Event,
    deadline: float | None,
    speaker: Speaker | None = None,
    store: RobotStateStore | None = None,
    controller: DashboardController | None = None,
) -> None:
    if settings.display_enabled:
        try:
            run_eyes(
                board,
                stop,
                settings.window_width,
                settings.window_height,
                settings.fullscreen,
                settings.fps,
                deadline,
                is_speaking=lambda: bool(getattr(speaker, "speaking", False)),
                store=store,
                controller=controller,
            )
            return
        except Exception:
            logger.exception("could not open the eye display; continuing without it")
    run_headless(board, stop, deadline)


def _make_speaker(settings: BodySettings, store: RobotStateStore) -> Speaker | None:
    if not settings.speech_enabled:
        logger.info("speech disabled")
        return None
    return create_speaker(
        settings.speech_rate,
        provider=settings.tts_provider,
        voice_hi=settings.tts_voice_hi,
        voice_en=settings.tts_voice_en,
        speaking_rate=settings.tts_speaking_rate,
        credentials_path=settings.google_credentials,
        store=store,
    )


def _camera_opener(settings: BodySettings) -> Callable[[], FrameSource] | None:
    if not settings.camera_enabled:
        return None

    def open_camera() -> FrameSource:
        return OpenCvCamera(settings.camera_index, settings.camera_width, settings.camera_height)

    return open_camera


def _look_settings(settings: BodySettings) -> LookSettings:
    return LookSettings(
        periodic_enabled=settings.periodic_look_enabled,
        interval_seconds=settings.look_interval_seconds,
        health_interval_seconds=settings.health_interval_seconds,
        max_idle_seconds=settings.max_idle_look_seconds,
        change_threshold=settings.change_threshold,
        upload_max_width=settings.upload_max_width,
        jpeg_quality=settings.jpeg_quality,
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m body.main", description="BEEBO BODY")
    parser.add_argument(
        "--seconds",
        type=float,
        default=0.0,
        help="Stop after this many seconds (0 = run until closed).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
