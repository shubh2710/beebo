"""Structured logging shared by BRAIN and BODY (standard library only)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

# Attributes every LogRecord has; anything else was passed via `extra=`.
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "service"}

_BASE_FACTORY = logging.getLogRecordFactory()
_CURRENT_SERVICE = "beebo"

# Third-party libraries that flood DEBUG logs with low-level socket/selector noise.
_NOISY_LOGGERS = ("httpcore", "httpx", "urllib3", "asyncio", "multipart", "google_genai")


class JsonFormatter(logging.Formatter):
    """Format records as one JSON object per line, including `extra` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "service": getattr(record, "service", None),
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _record_factory(*args: object, **kwargs: object) -> logging.LogRecord:
    record = _BASE_FACTORY(*args, **kwargs)
    record.service = _CURRENT_SERVICE
    return record


def setup_logging(service: str, level: str = "INFO", json_output: bool = False) -> None:
    """Configure the root logger. Safe to call more than once."""

    global _CURRENT_SERVICE
    _CURRENT_SERVICE = service
    logging.setLogRecordFactory(_record_factory)

    numeric_level = getattr(logging, level.strip().upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(numeric_level)
    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-8s [%(service)s] %(name)s: %(message)s")
        )

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(numeric_level)

    # Keep noisy HTTP/transport libraries at WARNING unless explicitly inspecting them,
    # so BEEBO's own DEBUG logs (HTTP comms, LLM requests/responses, STT) stay readable.
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
