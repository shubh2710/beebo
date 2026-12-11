"""Thread-safe real-time interaction state, audio levels, camera, sensors, and logs.

All background threads (microphone, voice listener, TTS, camera worker, system monitor)
write into `RobotStateStore`. The Pygame main loop reads an immutable `DashboardSnapshot`
30 times per second without ever blocking on I/O.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from body.hardware.manager import HardwareSnapshot


class InteractionState(StrEnum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    PROCESSING = "PROCESSING"
    GENERATING = "GENERATING"
    TTS_GENERATING = "TTS_GENERATING"
    SPEAKING = "SPEAKING"
    CAPTURING_IMAGE = "CAPTURING_IMAGE"
    ANALYZING_IMAGE = "ANALYZING_IMAGE"
    READING_SENSORS = "READING_SENSORS"
    EXECUTING_AGENT = "EXECUTING_AGENT"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


class LogStatus(StrEnum):
    INFO = "info"  # Blue
    WORKING = "working"  # Yellow
    SUCCESS = "success"  # Green
    ERROR = "error"  # Red


@dataclass(frozen=True)
class ActivityLogEntry:
    timestamp: str
    activity: str
    description: str
    status: LogStatus = LogStatus.INFO
    duration_ms: int | None = None


@dataclass(frozen=True)
class VoiceState:
    transcript: str = ""
    transcript_status: str = "Waiting for wake word"
    response_text: str = ""
    response_status: str = "Idle"
    tts_status: str = "Idle"
    audio_level: float = 0.0  # 0.0 .. 1.0 (real mic or playback amplitude)
    waveform: tuple[float, ...] = ()


@dataclass(frozen=True)
class CameraState:
    status: str = "Camera Off"
    connected: bool = False
    active: bool = False
    last_jpeg: bytes | None = None
    last_capture_ts: str = ""
    analysis_summary: str = ""
    flash_until: float = 0.0


@dataclass(frozen=True)
class SensorReading:
    name: str
    value: str
    unit: str
    status: str = "Online"
    updated_at: str = ""
    next_poll_at: str = ""


@dataclass(frozen=True)
class SystemMetrics:
    brain_online: bool = False
    cpu_percent: float = 0.0
    ram_percent: float = 0.0
    ram_available_mb: int = 0
    disk_percent: float = 0.0
    disk_free_gb: float = 0.0
    cpu_temp_c: float | None = None
    uptime_s: int = 0
    ip_address: str = "—"
    wifi_ssid: str = ""
    network_online: bool = False
    camera_ok: bool = False
    mic_ok: bool = False
    speaker_ok: bool = False


@dataclass(frozen=True)
class MemoryItemSummary:
    id: int
    text: str
    category: str = "general"
    created_at: str = ""


@dataclass(frozen=True)
class MemoryState:
    count: int = 0
    summary: str = ""
    items: tuple[MemoryItemSummary, ...] = ()
    pulse_until: float = 0.0
    last_saved_text: str = ""


@dataclass(frozen=True)
class SessionFileSummary:
    file_id: str
    filename: str
    size_bytes: int
    char_count: int = 0
    uploaded_at: str = ""


@dataclass(frozen=True)
class DashboardSnapshot:
    state: InteractionState
    activity_description: str
    state_started_at: float
    voice: VoiceState
    camera: CameraState
    sensors: tuple[SensorReading, ...]
    system: SystemMetrics
    logs: tuple[ActivityLogEntry, ...]
    logs_paused: bool = False
    hardware: HardwareSnapshot = HardwareSnapshot()
    memory: MemoryState = MemoryState()
    session_files: tuple[SessionFileSummary, ...] = ()


_MAX_LOGS = 200
_WAVEFORM_LEN = 48


def _now_ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


class RobotStateStore:
    """Single source of truth for real-time robot interaction state and telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = InteractionState.IDLE
        self._activity_desc = "Waiting for wake word"
        self._state_started_at = time.monotonic()

        self._transcript = ""
        self._transcript_status = "Waiting for wake word"
        self._response_text = ""
        self._response_status = "Idle"
        self._tts_status = "Idle"
        self._audio_level = 0.0
        self._waveform: deque[float] = deque([0.0] * _WAVEFORM_LEN, maxlen=_WAVEFORM_LEN)

        self._camera = CameraState()
        self._sensors: list[SensorReading] = []
        self._system = SystemMetrics()
        self._hardware = HardwareSnapshot()
        self._memory = MemoryState()
        self._session_files: list[SessionFileSummary] = []

        self._logs: deque[ActivityLogEntry] = deque(maxlen=_MAX_LOGS)
        self._logs_paused = False
        self._paused_logs_snapshot: tuple[ActivityLogEntry, ...] = ()

    def set_state(
        self,
        state: InteractionState,
        description: str,
        log_status: LogStatus | None = None,
        duration_ms: int | None = None,
    ) -> None:
        """Transition interaction state and emit an operational log event."""

        with self._lock:
            self._state = state
            self._activity_desc = description
            self._state_started_at = time.monotonic()
            status = log_status or _default_log_status(state)
            self._logs.append(
                ActivityLogEntry(
                    timestamp=_now_ts(),
                    activity=state.value,
                    description=description,
                    status=status,
                    duration_ms=duration_ms,
                )
            )

    def add_log(
        self,
        activity: str,
        description: str,
        status: LogStatus = LogStatus.INFO,
        duration_ms: int | None = None,
    ) -> None:
        with self._lock:
            self._logs.append(
                ActivityLogEntry(
                    timestamp=_now_ts(),
                    activity=activity,
                    description=description,
                    status=status,
                    duration_ms=duration_ms,
                )
            )

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()
            self._paused_logs_snapshot = ()

    def toggle_pause_logs(self) -> bool:
        with self._lock:
            self._logs_paused = not self._logs_paused
            if self._logs_paused:
                self._paused_logs_snapshot = tuple(self._logs)
            else:
                self._paused_logs_snapshot = ()
            return self._logs_paused

    def update_voice(
        self,
        *,
        transcript: str | None = None,
        transcript_status: str | None = None,
        response_text: str | None = None,
        response_status: str | None = None,
        tts_status: str | None = None,
    ) -> None:
        with self._lock:
            if transcript is not None:
                self._transcript = transcript
            if transcript_status is not None:
                self._transcript_status = transcript_status
            if response_text is not None:
                self._response_text = response_text
            if response_status is not None:
                self._response_status = response_status
            if tts_status is not None:
                self._tts_status = tts_status

    def push_audio_level(self, level: float) -> None:
        clamped = min(1.0, max(0.0, float(level)))
        with self._lock:
            self._audio_level = clamped
            self._waveform.append(clamped)

    def update_camera(
        self,
        *,
        status: str | None = None,
        connected: bool | None = None,
        active: bool | None = None,
        last_jpeg: bytes | None = None,
        analysis_summary: str | None = None,
        trigger_flash: bool = False,
    ) -> None:
        with self._lock:
            cur = self._camera
            self._camera = CameraState(
                status=status if status is not None else cur.status,
                connected=connected if connected is not None else cur.connected,
                active=active if active is not None else cur.active,
                last_jpeg=last_jpeg if last_jpeg is not None else cur.last_jpeg,
                last_capture_ts=_now_ts() if last_jpeg is not None else cur.last_capture_ts,
                analysis_summary=(
                    analysis_summary if analysis_summary is not None else cur.analysis_summary
                ),
                flash_until=time.monotonic() + 0.6 if trigger_flash else cur.flash_until,
            )

    def update_sensors(self, sensors: list[SensorReading]) -> None:
        with self._lock:
            self._sensors = list(sensors)

    def update_system(self, **kwargs: object) -> None:
        with self._lock:
            data = self._system.__dict__.copy()
            for key, value in kwargs.items():
                if key in data:
                    data[key] = value
            self._system = SystemMetrics(**data)

    def update_hardware(self, hardware: HardwareSnapshot) -> None:
        with self._lock:
            self._hardware = hardware

    def update_memory(
        self,
        *,
        count: int | None = None,
        summary: str | None = None,
        items: list[MemoryItemSummary] | None = None,
        saved_text: str | None = None,
    ) -> None:
        with self._lock:
            cur = self._memory
            self._memory = MemoryState(
                count=count if count is not None else cur.count,
                summary=summary if summary is not None else cur.summary,
                items=tuple(items) if items is not None else cur.items,
                pulse_until=time.monotonic() + 3.2 if saved_text else cur.pulse_until,
                last_saved_text=saved_text if saved_text else cur.last_saved_text,
            )

    def trigger_memory_pulse(self, saved_text: str) -> None:
        with self._lock:
            cur = self._memory
            self._memory = MemoryState(
                count=cur.count + 1,
                summary=cur.summary,
                items=cur.items,
                pulse_until=time.monotonic() + 3.2,
                last_saved_text=saved_text,
            )
            self._logs.append(
                ActivityLogEntry(
                    timestamp=_now_ts(),
                    activity="MEMORY",
                    description=f"Saved to memory: {saved_text[:90]}",
                    status=LogStatus.SUCCESS,
                )
            )

    def update_session_files(self, files: list[SessionFileSummary]) -> None:
        with self._lock:
            self._session_files = list(files)

    def snapshot(self) -> DashboardSnapshot:
        with self._lock:
            logs = self._paused_logs_snapshot if self._logs_paused else tuple(self._logs)
            return DashboardSnapshot(
                state=self._state,
                activity_description=self._activity_desc,
                state_started_at=self._state_started_at,
                voice=VoiceState(
                    transcript=self._transcript,
                    transcript_status=self._transcript_status,
                    response_text=self._response_text,
                    response_status=self._response_status,
                    tts_status=self._tts_status,
                    audio_level=self._audio_level,
                    waveform=tuple(self._waveform),
                ),
                camera=self._camera,
                sensors=tuple(self._sensors),
                system=self._system,
                logs=logs,
                logs_paused=self._logs_paused,
                hardware=self._hardware,
                memory=self._memory,
                session_files=tuple(self._session_files),
            )


def _default_log_status(state: InteractionState) -> LogStatus:
    if state is InteractionState.ERROR:
        return LogStatus.ERROR
    if state in (InteractionState.COMPLETED, InteractionState.IDLE):
        return LogStatus.SUCCESS if state is InteractionState.COMPLETED else LogStatus.INFO
    if state in (
        InteractionState.TRANSCRIBING,
        InteractionState.PROCESSING,
        InteractionState.GENERATING,
        InteractionState.TTS_GENERATING,
        InteractionState.CAPTURING_IMAGE,
        InteractionState.ANALYZING_IMAGE,
        InteractionState.READING_SENSORS,
        InteractionState.EXECUTING_AGENT,
    ):
        return LogStatus.WORKING
    return LogStatus.INFO
