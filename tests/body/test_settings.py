import pytest

from body.config.settings import BodySettings


def test_defaults_and_brain_url(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("BEEBO_BODY_BRAIN_HOST", "BEEBO_BODY_BRAIN_PORT"):
        monkeypatch.delenv(var, raising=False)
    s = BodySettings(_env_file=None)
    assert s.brain_url == "http://127.0.0.1:8000"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEEBO_BODY_BRAIN_HOST", "192.168.1.50")
    monkeypatch.setenv("BEEBO_BODY_BRAIN_PORT", "8100")
    assert BodySettings(_env_file=None).brain_url == "http://192.168.1.50:8100"
