"""Tests for HardwareManager validation/toggles, hardware skills, and new dashboard tabs."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from body.eyes.animator import EyeAnimator
from body.hardware.manager import HardwareManager
from body.state.store import MemoryItemSummary, RobotStateStore, SessionFileSummary
from body.ui.dashboard import draw_dashboard
from body.ui.panels import TABS
from brain.skills.actions import ActionContext, build_builtin_actions
from shared.constants import (
    ACTION_MOVE_CAMERA,
    ACTION_MOVE_ROBOT,
    ACTION_READ_SENSORS,
    ACTION_SCAN_OBSTACLES,
)


def test_hardware_manager_probes_and_toggles_cleanly() -> None:
    store = RobotStateStore()
    hw = HardwareManager(store=store)
    snap = hw.snapshot()
    assert snap.motors.enabled is True
    assert snap.ultrasonic.enabled is True
    assert snap.ldr.enabled is True
    assert snap.camera_mount.enabled is True
    assert snap.tft_display.enabled is True

    # Toggle motors OFF -> move reports OFF
    assert hw.set_enabled("motors", False) is True
    assert "switched OFF" in hw.move("forward", speed=70, duration_s=1.0)
    assert hw.set_enabled("ultrasonic", False) is True
    assert "switched OFF" in hw.scan_obstacles("sweep")
    assert hw.set_enabled("camera_mount", False) is True
    assert "switched OFF" in hw.move_camera(45, 120)

    report = hw.read_all_sensors()
    assert "Ultrasonic:" in report
    assert "LDR Light:" in report
    assert "GC9A01 TFT:" in report
    hw.close()


def test_hardware_agentic_actions() -> None:
    actions = build_builtin_actions()
    ctx = ActionContext(can_capture=True, can_hardware=True)

    m = actions.run("move_robot", {"direction": "forward", "speed": 80, "duration_s": 1.5}, ctx)
    assert m.requested_action == ACTION_MOVE_ROBOT
    assert m.action_args == {"direction": "forward", "speed": 80, "duration_s": 1.5}

    s = actions.run("scan_obstacles", {"mode": "sweep"}, ctx)
    assert s.requested_action == ACTION_SCAN_OBSTACLES

    r = actions.run("read_sensors", {}, ctx)
    assert r.requested_action == ACTION_READ_SENSORS

    c = actions.run("move_camera", {"pan": 120, "tilt": 75}, ctx)
    assert c.requested_action == ACTION_MOVE_CAMERA
    assert c.action_args == {"pan": 120, "tilt": 75}


def test_all_dashboard_tabs_and_memory_pulse_render_offscreen() -> None:
    pygame.display.init()
    try:
        surface = pygame.Surface((1280, 720))
        store = RobotStateStore()
        store.update_memory(
            count=2,
            summary="Remembered owner name and lab layout.",
            items=[
                MemoryItemSummary(id=1, text="Owner is Shubham", category="name"),
                MemoryItemSummary(id=2, text="Charger near window", category="map"),
            ],
            saved_text="Charger near window",
        )
        store.update_session_files(
            [SessionFileSummary(file_id="abc", filename="plan.md", size_bytes=2048, char_count=900)]
        )
        frame = EyeAnimator().update(0.1)
        snap = store.snapshot()

        for tab in TABS:
            hitboxes: dict[str, pygame.Rect] = {}
            draw_dashboard(surface, frame, snap, active_tab=tab, hitboxes=hitboxes)
            assert "tab:MEMORY" in hitboxes
            assert "action:upload_file" in hitboxes
    finally:
        pygame.display.quit()
