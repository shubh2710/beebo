import pytest
from pydantic import ValidationError

from brain.config.settings import BrainSettings


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("BEEBO_BRAIN_HOST", "BEEBO_BRAIN_PORT", "BEEBO_LOG_LEVEL", "BEEBO_LOG_JSON"):
        monkeypatch.delenv(var, raising=False)
    s = BrainSettings(_env_file=None)
    assert (s.host, s.port, s.log_level, s.log_json) == ("127.0.0.1", 8000, "INFO", False)


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEEBO_BRAIN_HOST", "0.0.0.0")
    monkeypatch.setenv("BEEBO_BRAIN_PORT", "9000")
    monkeypatch.setenv("BEEBO_LOG_JSON", "true")
    s = BrainSettings(_env_file=None)
    assert (s.host, s.port, s.log_json) == ("0.0.0.0", 9000, True)


def test_invalid_port_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEEBO_BRAIN_PORT", "70000")
    with pytest.raises(ValidationError):
        BrainSettings(_env_file=None)


def test_ollama_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "BEEBO_BRAIN_OLLAMA_HOST",
        "BEEBO_BRAIN_OLLAMA_PORT",
        "BEEBO_BRAIN_OLLAMA_MODEL",
        "BEEBO_BRAIN_OLLAMA_TIMEOUT_SECONDS",
        "BEEBO_BRAIN_MAX_IMAGE_BYTES",
    ):
        monkeypatch.delenv(var, raising=False)
    settings = BrainSettings(_env_file=None)
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_model == "gemma3:4b"
    assert settings.ollama_timeout_seconds == 120.0
    assert settings.max_image_bytes == 5_000_000


def test_ollama_timeout_and_blank_model_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEEBO_BRAIN_OLLAMA_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValidationError):
        BrainSettings(_env_file=None)
    monkeypatch.setenv("BEEBO_BRAIN_OLLAMA_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("BEEBO_BRAIN_OLLAMA_MODEL", "   ")
    with pytest.raises(ValidationError):
        BrainSettings(_env_file=None)
