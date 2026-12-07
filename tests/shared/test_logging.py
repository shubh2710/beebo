import json
import logging

from shared.logging_config import JsonFormatter, setup_logging


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello %s", ("bob",), None)
    record.service = "svc"
    record.version = "1.2.3"
    data = json.loads(JsonFormatter().format(record))
    assert data["message"] == "hello bob"
    assert data["level"] == "INFO"
    assert data["service"] == "svc"
    assert data["version"] == "1.2.3"
    assert "timestamp" in data


def test_setup_logging_sets_level_and_single_handler() -> None:
    setup_logging("svc", "DEBUG", json_output=True)
    setup_logging("svc", "WARNING", json_output=False)
    root = logging.getLogger()
    assert root.level == logging.WARNING
    assert len(root.handlers) == 1
