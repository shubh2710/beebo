import socket

import pytest

from body.config.settings import get_settings
from body.main import main


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_main_runs_headless_without_brain_and_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEEBO_BODY_DISPLAY_ENABLED", "false")
    monkeypatch.setenv("BEEBO_BODY_CAMERA_ENABLED", "false")
    monkeypatch.setenv("BEEBO_BODY_BRAIN_PORT", str(_free_port()))
    get_settings.cache_clear()
    try:
        assert main(["--seconds", "0.3"]) == 0
    finally:
        get_settings.cache_clear()
