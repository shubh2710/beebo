"""Frame helpers: shrink and JPEG-encode for upload, and detect when the view changed."""

from __future__ import annotations

import cv2
import numpy as np

# Frames are compared at this tiny grayscale size, which ignores sensor noise and is cheap
# enough for a Raspberry Pi.
_COMPARE_SIZE = (32, 24)


def encode_jpeg(frame: np.ndarray, max_width: int, quality: int) -> bytes:
    """Downscale to at most max_width (keeping aspect) and encode as JPEG."""

    height, width = frame.shape[:2]
    if width > max_width:
        new_height = max(1, round(height * max_width / width))
        frame = cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed.")
    return buffer.tobytes()


class FrameChangeDetector:
    """Says whether a frame differs enough from the last frame that was accepted."""

    def __init__(self, threshold: float) -> None:
        self._threshold = threshold
        self._reference: np.ndarray | None = None

    def changed(self, frame: np.ndarray) -> bool:
        """True for the first frame or a big enough change. Does not update the reference."""

        if self._reference is None:
            return True
        return _difference(self._reference, _thumbnail(frame)) >= self._threshold

    def accept(self, frame: np.ndarray) -> None:
        """Use this frame as the new reference (call after it was sent)."""

        self._reference = _thumbnail(frame)


def _thumbnail(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.resize(gray, _COMPARE_SIZE, interpolation=cv2.INTER_AREA)


def _difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(cv2.absdiff(a, b)))
