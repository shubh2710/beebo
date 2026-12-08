import pytest

from body.config.settings import get_settings as get_body_settings
from brain.config.settings import get_settings as get_brain_settings


@pytest.fixture(autouse=True)
def quiet_side_effects(monkeypatch: pytest.MonkeyPatch):
    """Tests must not speak out loud or write the AI response log."""

    monkeypatch.setenv("BEEBO_BODY_SPEECH_ENABLED", "false")
    monkeypatch.setenv("BEEBO_BODY_LISTEN_ENABLED", "false")
    monkeypatch.setenv("BEEBO_BRAIN_AI_LOG_FILE", "")
    get_body_settings.cache_clear()
    get_brain_settings.cache_clear()
    yield
    get_body_settings.cache_clear()
    get_brain_settings.cache_clear()
