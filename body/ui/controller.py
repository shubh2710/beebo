"""Non-blocking action controller for interactive dashboard buttons.

All HTTP and hardware calls are dispatched on short daemon threads so clicking any button
in the Pygame dashboard (hardware toggles, motor drive, ultrasonic scan, camera pan/tilt,
file upload, memory delete) never blocks the 30 FPS rendering loop.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from body.communication.brain_client import BrainClient
from body.hardware.manager import HardwareManager
from body.state.store import (
    LogStatus,
    MemoryItemSummary,
    RobotStateStore,
    SessionFileSummary,
)

logger = logging.getLogger(__name__)


class DashboardController:
    """Bridges dashboard button clicks to BrainClient and HardwareManager asynchronously."""

    def __init__(
        self,
        brain: BrainClient | None,
        hardware: HardwareManager | None,
        store: RobotStateStore,
    ) -> None:
        self._brain = brain
        self._hardware = hardware
        self._store = store
        self._file_dialog_open = False

    def _run_async(self, name: str, fn: object) -> None:
        def _target() -> None:
            try:
                fn()  # type: ignore[operator]
            except Exception as exc:
                logger.warning("[UI] action '%s' failed: %s", name, exc)
                self._store.add_log("UI", f"{name} failed: {exc}", status=LogStatus.ERROR)

        threading.Thread(target=_target, name=f"ui-{name}", daemon=True).start()

    def refresh_memories(self) -> None:
        if self._brain is None:
            return

        def _work() -> None:
            data = self._brain.list_memories()  # type: ignore[union-attr]
            if data is None:
                return
            raw_items = data.get("items", [])
            items = [
                MemoryItemSummary(
                    id=int(it.get("id", 0)),
                    text=str(it.get("text", "")),
                    category=str(it.get("category", "general")),
                    created_at=str(it.get("created_at", "")),
                )
                for it in raw_items
                if isinstance(it, dict)
            ]
            self._store.update_memory(
                count=int(data.get("count", len(items))),
                summary=str(data.get("summary", "")),
                items=items,
            )

        self._run_async("refresh-memories", _work)

    def delete_memory(self, memory_id: int) -> None:
        if self._brain is None:
            return

        def _work() -> None:
            ok = self._brain.delete_memory(memory_id)  # type: ignore[union-attr]
            if ok:
                self._store.add_log(
                    "MEMORY", f"Deleted memory #{memory_id}", status=LogStatus.INFO
                )
                self.refresh_memories()

        self._run_async("delete-memory", _work)

    def refresh_files(self) -> None:
        if self._brain is None:
            return

        def _work() -> None:
            raw_files = self._brain.list_files()  # type: ignore[union-attr]
            items = [
                SessionFileSummary(
                    file_id=str(f.get("file_id", "")),
                    filename=str(f.get("filename", "")),
                    size_bytes=int(f.get("size_bytes", 0)),
                    char_count=int(f.get("char_count", 0)),
                    uploaded_at=str(f.get("uploaded_at", "")),
                )
                for f in raw_files
                if isinstance(f, dict)
            ]
            self._store.update_session_files(items)

        self._run_async("refresh-files", _work)

    def open_file_upload_dialog(self) -> None:
        if self._brain is None or self._file_dialog_open:
            return
        self._file_dialog_open = True

        def _work() -> None:
            try:
                import tkinter as tk
                from tkinter import filedialog

                root = tk.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                selected = filedialog.askopenfilename(
                    title="Select a file for BEEBO to read (session only)",
                    filetypes=[
                        (
                            "Readable files",
                            "*.txt *.md *.csv *.json *.py *.log *.yaml *.yml *.pdf",
                        ),
                        ("All files", "*.*"),
                    ],
                )
                root.destroy()
            except Exception as exc:
                self._store.add_log(
                    "FILES", f"File dialog unavailable: {exc}", status=LogStatus.ERROR
                )
                return
            finally:
                self._file_dialog_open = False

            if not selected:
                return
            path = Path(selected)
            res = self._brain.upload_file(path)  # type: ignore[union-attr]
            if res is not None:
                self._store.add_log(
                    "FILES",
                    f"Loaded '{path.name}' for this session (not saved to memory)",
                    status=LogStatus.SUCCESS,
                )
                self.refresh_files()
            else:
                self._store.add_log(
                    "FILES", f"Could not upload '{path.name}'", status=LogStatus.ERROR
                )

        self._run_async("upload-file", _work)

    def delete_file(self, file_id: str) -> None:
        if self._brain is None:
            return

        def _work() -> None:
            if self._brain.delete_file(file_id):  # type: ignore[union-attr]
                self._store.add_log("FILES", "Removed session file", status=LogStatus.INFO)
                self.refresh_files()

        self._run_async("delete-file", _work)

    def toggle_hardware(self, component: str, enabled: bool) -> None:
        if self._hardware is None:
            return
        self._run_async(
            f"toggle-{component}",
            lambda: self._hardware.set_enabled(component, enabled),  # type: ignore[union-attr]
        )

    def move_robot(self, direction: str) -> None:
        if self._hardware is None:
            return

        def _work() -> None:
            msg = self._hardware.move(direction, speed=65, duration_s=1.0)  # type: ignore[union-attr]
            self._store.add_log("MOTORS", msg, status=LogStatus.INFO)

        self._run_async(f"move-{direction}", _work)

    def scan_obstacles(self) -> None:
        if self._hardware is None:
            return

        def _work() -> None:
            msg = self._hardware.scan_obstacles("sweep")  # type: ignore[union-attr]
            self._store.add_log("ULTRASONIC", msg, status=LogStatus.INFO)

        self._run_async("scan-obstacles", _work)

    def nudge_camera(self, d_pan: int, d_tilt: int) -> None:
        if self._hardware is None:
            return

        def _work() -> None:
            cur = self._hardware.snapshot().camera_mount  # type: ignore[union-attr]
            msg = self._hardware.move_camera(cur.pan_angle + d_pan, cur.tilt_angle + d_tilt)  # type: ignore[union-attr]
            self._store.add_log("CAMERA", msg, status=LogStatus.INFO)

        self._run_async("move-camera", _work)

    def center_camera(self) -> None:
        if self._hardware is None:
            return

        def _work() -> None:
            msg = self._hardware.move_camera(90, 90)  # type: ignore[union-attr]
            self._store.add_log("CAMERA", msg, status=LogStatus.INFO)

        self._run_async("center-camera", _work)
