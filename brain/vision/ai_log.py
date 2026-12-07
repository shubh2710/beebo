"""Record of what the local model said about each image: one JSON object per line."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from shared.schemas.reaction import Reaction
from shared.schemas.vision import Observation

logger = logging.getLogger(__name__)

_MAX_BYTES = 1_000_000
_BACKUPS = 3


class AiResponseLog:
    """Rotating JSONL file (about 4 MB at most). An empty path turns it off.

    The file is only created when the first response is recorded.
    """

    def __init__(self, path: str) -> None:
        self._path = path.strip()
        self._handler: RotatingFileHandler | None = None
        self._failed = False

    def record(
        self,
        model: str,
        observation: Observation,
        reaction: Reaction,
        processing_time_ms: int,
    ) -> None:
        handler = self._open()
        if handler is None:
            return
        line = json.dumps(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "model": model,
                "processing_time_ms": processing_time_ms,
                "description": observation.description,
                "objects": observation.objects,
                "scene": observation.scene,
                "expression": reaction.expression.value,
                "reason": reaction.reason,
            },
            ensure_ascii=False,
        )
        handler.handle(logging.makeLogRecord({"msg": line, "levelno": logging.INFO}))

    def close(self) -> None:
        if self._handler is not None:
            self._handler.close()
            self._handler = None

    def _open(self) -> RotatingFileHandler | None:
        if not self._path or self._failed:
            return None
        if self._handler is None:
            try:
                target = Path(self._path)
                target.parent.mkdir(parents=True, exist_ok=True)
                self._handler = RotatingFileHandler(
                    target, maxBytes=_MAX_BYTES, backupCount=_BACKUPS, encoding="utf-8"
                )
            except OSError as exc:
                self._failed = True
                logger.warning("AI response log disabled: %s", exc)
                return None
        return self._handler
