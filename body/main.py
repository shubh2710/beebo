"""BEEBO BODY entry point. Run from the repository root: python -m body.main

Milestone 1: loads configuration and logs only. Camera, eyes and
networking arrive in later milestones.
"""

from __future__ import annotations

import logging

from body.config import get_settings
from shared.constants import APP_VERSION, SERVICE_BODY
from shared.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main() -> int:
    settings = get_settings()
    setup_logging(SERVICE_BODY, settings.log_level, settings.log_json)
    logger.info(
        "BEEBO BODY started (foundation only)",
        extra={"version": APP_VERSION, "brain_url": settings.brain_url},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
