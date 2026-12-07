"""The AI response log: console line and JSONL file."""

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain.api.vision import get_vision_client
from brain.config.settings import get_settings
from brain.main import create_app
from brain.vision.ai_log import AiResponseLog
from shared.schemas.reaction import Expression, Reaction
from shared.schemas.vision import Observation

_OBSERVATION = Observation(description="A cat on a sofa.", objects=["cat", "sofa"], scene="indoor")
_REACTION = Reaction(expression=Expression.HAPPY, reason="An animal friend is here.")


class StubVision:
    async def analyze(self, image_bytes: bytes) -> Observation:
        return _OBSERVATION


def test_record_writes_one_json_line_per_response(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "ai.jsonl"
    log = AiResponseLog(str(path))
    log.record("gemma3:4b", _OBSERVATION, _REACTION, 1234)
    log.record("gemma3:4b", _OBSERVATION, _REACTION, 99)
    log.close()

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["description"] == "A cat on a sofa."
    assert first["objects"] == ["cat", "sofa"]
    assert first["expression"] == "happy"
    assert first["model"] == "gemma3:4b"
    assert first["processing_time_ms"] == 1234
    assert "timestamp" in first


def test_empty_path_writes_nothing(tmp_path: Path) -> None:
    log = AiResponseLog("")
    log.record("m", _OBSERVATION, _REACTION, 1)
    log.close()
    assert list(tmp_path.iterdir()) == []


def test_file_is_not_created_until_first_response(tmp_path: Path) -> None:
    path = tmp_path / "ai.jsonl"
    AiResponseLog(str(path)).close()
    assert not path.exists()


def test_unwritable_path_does_not_break_analysis(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    log = AiResponseLog(str(blocker / "ai.jsonl"))
    log.record("m", _OBSERVATION, _REACTION, 1)
    log.record("m", _OBSERVATION, _REACTION, 1)


def test_analyze_logs_the_response_to_console_and_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "ai.jsonl"
    monkeypatch.setenv("BEEBO_BRAIN_AI_LOG_FILE", str(path))
    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_vision_client] = StubVision
    with caplog.at_level(logging.INFO, logger="brain.api.vision"), TestClient(app) as client:
        client.post(
            "/api/v1/vision/analyze",
            files={"image": ("frame.jpg", b"\xff\xd8\xff\xd9", "image/jpeg")},
        )

    assert "AI response: A cat on a sofa. | objects: cat, sofa" in caplog.text
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert record["description"] == "A cat on a sofa."
    assert record["expression"] == "happy"
