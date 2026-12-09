"""Tests for the centralized RobotStateStore, SystemMonitor, and Two-Panel Dashboard."""

from __future__ import annotations

import pygame

from body.eyes.animator import EyeFrame
from body.eyes.shapes import shapes_for
from body.state.store import InteractionState, LogStatus, RobotStateStore, SensorReading
from body.system.telemetry import SystemMonitor
from body.ui.dashboard import draw_dashboard
from shared.schemas.reaction import Expression


def test_state_store_transitions_logs_pause_and_clear() -> None:
    store = RobotStateStore()
    store.set_state(InteractionState.LISTENING, "Wake word heard")
    store.update_voice(transcript="Beebo how are you?", transcript_status="Heard")
    store.push_audio_level(0.75)

    snap = store.snapshot()
    assert snap.state is InteractionState.LISTENING
    assert snap.voice.transcript == "Beebo how are you?"
    assert snap.voice.audio_level == 0.75
    assert len(snap.logs) == 1

    assert store.toggle_pause_logs() is True
    store.add_log("EXTRA", "Added while paused", LogStatus.INFO)
    assert len(store.snapshot().logs) == 1  # paused view stays frozen

    assert store.toggle_pause_logs() is False
    assert len(store.snapshot().logs) == 2

    store.clear_logs()
    assert len(store.snapshot().logs) == 0


def test_system_monitor_samples_real_metrics_without_crashing() -> None:
    store = RobotStateStore()
    SystemMonitor(store, interval_seconds=2.0).sample_once()
    snap = store.snapshot()
    assert 0.0 <= snap.system.cpu_percent <= 100.0
    assert 0.0 <= snap.system.ram_percent <= 100.0
    assert 0.0 <= snap.system.disk_percent <= 100.0


def test_draw_dashboard_renders_all_states_and_expressions_offscreen() -> None:
    store = RobotStateStore()
    store.update_voice(
        transcript="Beebo what is my Raspberry Pi temperature?",
        transcript_status="Finalized",
        response_text="Your Raspberry Pi is 46 degrees, nice and cool!",
        response_status="Speaking",
        tts_status="Playing audio",
    )
    store.update_system(
        brain_online=True,
        cpu_percent=42.0,
        ram_percent=61.0,
        ram_available_mb=2048,
        disk_percent=38.0,
        disk_free_gb=24.5,
        cpu_temp_c=46.0,
        uptime_s=3700,
        ip_address="192.168.1.50",
        camera_ok=True,
        mic_ok=True,
        speaker_ok=True,
    )
    store.update_sensors([SensorReading(name="CPU Thermal", value="46.0", unit="°C")])
    for lvl in (0.1, 0.5, 0.9, 0.3):
        store.push_audio_level(lvl)

    for size in ((1280, 720), (800, 480)):
        surface = pygame.Surface(size)
        for state in InteractionState:
            store.set_state(state, f"Testing {state.value}")
            snap = store.snapshot()
            for expr in (Expression.NEUTRAL, Expression.HAPPY, Expression.SLEEPY, Expression.SAD):
                left, right = shapes_for(expr)
                frame = EyeFrame(
                    left=left, right=right, gaze_x=0.1, gaze_y=-0.1, expression=expr, elapsed_s=1.2
                )
                pause_btn, clear_btn = draw_dashboard(surface, frame, snap)
                assert pause_btn.width > 0 and clear_btn.width > 0
