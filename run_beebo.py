"""One-click launcher for BEEBO (starts BRAIN, waits until healthy, then starts BODY).

Works on both Windows and Raspberry Pi / Linux.
When BODY exits (Esc / Q / window close) or you press Ctrl+C, BRAIN is stopped cleanly.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEALTH_TIMEOUT_SECONDS = 25.0


def find_python() -> str:
    """Prefer the project's .venv Python if it exists, otherwise current interpreter."""

    candidates = (
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
        ROOT / ".venv" / "bin" / "python3",
    )
    for path in candidates:
        if path.is_file():
            return str(path)
    return sys.executable


def read_brain_port() -> int:
    """Read BEEBO_BRAIN_PORT from environment or .env (default 8000)."""

    env_val = os.environ.get("BEEBO_BRAIN_PORT", "").strip()
    if env_val.isdigit():
        return int(env_val)
    env_file = ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped.startswith("BEEBO_BRAIN_PORT="):
                val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                if val.isdigit():
                    return int(val)
    return 8000


def wait_for_brain(brain_proc: subprocess.Popen[bytes], port: int) -> bool:
    """Poll BRAIN /health until ready, or return False if BRAIN exits or times out."""

    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + HEALTH_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if brain_proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.4)
    return False


def stop_process(proc: subprocess.Popen[bytes] | None, name: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    print(f"[BEEBO] Stopping {name}...")
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)


def main() -> int:
    python_exe = find_python()
    port = read_brain_port()
    print(f"[BEEBO] Using Python: {python_exe}")
    print(f"[BEEBO] Starting BRAIN on port {port}...")

    brain_proc: subprocess.Popen[bytes] | None = None
    body_proc: subprocess.Popen[bytes] | None = None

    def _handle_signal(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        brain_proc = subprocess.Popen([python_exe, "-m", "brain.main"], cwd=str(ROOT))
        if wait_for_brain(brain_proc, port):
            print("[BEEBO] BRAIN is ready. Starting BODY...")
        elif brain_proc.poll() is not None:
            print(f"[BEEBO] BRAIN exited early with code {brain_proc.returncode}.")
            return brain_proc.returncode or 1
        else:
            print("[BEEBO] BRAIN is still starting; launching BODY anyway...")

        body_proc = subprocess.Popen([python_exe, "-m", "body.main"], cwd=str(ROOT))
        return body_proc.wait()
    except KeyboardInterrupt:
        print("\n[BEEBO] Interrupted. Shutting down...")
        return 0
    finally:
        stop_process(body_proc, "BODY")
        stop_process(brain_proc, "BRAIN")
        print("[BEEBO] Stopped.")


if __name__ == "__main__":
    raise SystemExit(main())
