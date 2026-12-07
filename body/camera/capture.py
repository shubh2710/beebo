"""Webcam capture with OpenCV. Used only from the look worker thread, never the eye loop."""

from __future__ import annotations

import logging
import sys
from typing import Protocol

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FrameSource(Protocol):
    def read(self) -> np.ndarray | None: ...

    def close(self) -> None: ...


class CameraError(Exception):
    """The camera could not be opened."""


class OpenCvCamera:
    """A USB webcam (or laptop camera) read through OpenCV."""

    def __init__(self, index: int, width: int, height: int) -> None:
        self._capture = cv2.VideoCapture(index, _backend())
        if not self._capture.isOpened():
            self._capture.release()
            raise CameraError(
                f"Could not open camera {index}. Check BEEBO_BODY_CAMERA_INDEX and that no "
                "other app is using it."
            )
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Keep only the newest frame so a slow look does not get a stale picture.
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        logger.info(
            "camera opened",
            extra={
                "index": index,
                "width": int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            },
        )

    def read(self) -> np.ndarray | None:
        # Drop one buffered frame where the backend ignores CAP_PROP_BUFFERSIZE.
        self._capture.grab()
        ok, frame = self._capture.read()
        return frame if ok else None

    def close(self) -> None:
        self._capture.release()


def _backend() -> int:
    # DirectShow opens much faster than the default MSMF backend on Windows.
    if sys.platform == "win32":
        return cv2.CAP_DSHOW
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    return cv2.CAP_ANY
