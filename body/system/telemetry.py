"""Background Raspberry Pi / host system telemetry and real sensor collector.

Runs on its own daemon thread so hardware polling never blocks the 30 FPS dashboard or audio.
Only reports real connected hardware/sensors — never fabricates readings.
"""

from __future__ import annotations

import logging
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from body.state.store import RobotStateStore, SensorReading

logger = logging.getLogger(__name__)

_THERMAL_ZONE = Path("/sys/class/thermal/thermal_zone0/temp")


def read_cpu_temp_c() -> float | None:
    """Read real CPU/SoC temperature in Celsius if exposed by the OS (e.g. Raspberry Pi)."""

    if _THERMAL_ZONE.is_file():
        try:
            raw = _THERMAL_ZONE.read_text(encoding="utf-8").strip()
            return round(int(raw) / 1000.0, 1)
        except (OSError, ValueError):
            pass

    try:
        import psutil

        temps = getattr(psutil, "sensors_temperatures", lambda: {})()
        for entries in (temps or {}).values():
            for entry in entries:
                if entry.current is not None and entry.current > 0:
                    return round(float(entry.current), 1)
    except Exception:
        pass
    return None


def read_local_ip() -> tuple[str, bool]:
    """Local LAN IP address and whether a network route exists."""

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.settimeout(0.5)
        sock.connect(("8.8.8.8", 80))
        return str(sock.getsockname()[0]), True
    except OSError:
        return "Offline", False
    finally:
        sock.close()


def read_wifi_ssid() -> str:
    """Wi-Fi SSID on Linux/Raspberry Pi when `iwgetid` is available."""

    if not sys.platform.startswith("linux"):
        return ""
    exe = shutil.which("iwgetid")
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "-r"], capture_output=True, text=True, timeout=1.5, check=False)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


class SystemMonitor:
    """Periodically collects CPU, RAM, disk, uptime, network, and real thermal sensors."""

    def __init__(self, store: RobotStateStore, interval_seconds: float = 2.0) -> None:
        self._store = store
        self._interval = max(1.0, interval_seconds)

    def sample_once(self) -> None:
        cpu_pct = 0.0
        ram_pct = 0.0
        ram_avail_mb = 0
        disk_pct = 0.0
        disk_free_gb = 0.0
        uptime_s = 0

        try:
            import psutil

            cpu_pct = float(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            ram_pct = float(vm.percent)
            ram_avail_mb = int(vm.available // (1024 * 1024))
            disk = psutil.disk_usage(str(Path.home().anchor or "/"))
            disk_pct = float(disk.percent)
            disk_free_gb = round(disk.free / (1024**3), 1)
            uptime_s = max(0, int(time.time() - psutil.boot_time()))
        except Exception as exc:
            logger.debug("psutil sample skipped: %s", exc)

        temp_c = read_cpu_temp_c()
        ip_addr, net_ok = read_local_ip()
        wifi = read_wifi_ssid()

        self._store.update_system(
            cpu_percent=cpu_pct,
            ram_percent=ram_pct,
            ram_available_mb=ram_avail_mb,
            disk_percent=disk_pct,
            disk_free_gb=disk_free_gb,
            cpu_temp_c=temp_c,
            uptime_s=uptime_s,
            ip_address=ip_addr,
            wifi_ssid=wifi,
            network_online=net_ok,
        )

        # Populate ONLY real connected sensors (never fabricate sensor readings).
        sensors: list[SensorReading] = []
        now = datetime.now()
        next_at = (now + timedelta(seconds=self._interval)).strftime("%H:%M:%S")
        now_s = now.strftime("%H:%M:%S")
        if temp_c is not None:
            sensors.append(
                SensorReading(
                    name="CPU Thermal",
                    value=f"{temp_c:.1f}",
                    unit="°C",
                    status="Warning" if temp_c >= 75.0 else "Online",
                    updated_at=now_s,
                    next_poll_at=next_at,
                )
            )
        self._store.update_sensors(sensors)

    def run(self, stop: threading.Event) -> None:
        # Warm up psutil CPU percent counter.
        try:
            import psutil

            psutil.cpu_percent(interval=None)
        except Exception:
            pass
        while not stop.is_set():
            try:
                self.sample_once()
            except Exception:
                logger.debug("system telemetry sample failed", exc_info=True)
            stop.wait(self._interval)
