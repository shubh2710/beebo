"""JPEG encoding and change detection on synthetic frames (no camera needed)."""

import cv2
import numpy as np

from body.camera.frames import FrameChangeDetector, encode_jpeg


def _frame(value: int, width: int = 640, height: int = 480) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_encode_jpeg_downscales_and_keeps_aspect() -> None:
    data = encode_jpeg(_frame(120), max_width=320, quality=70)
    assert data.startswith(b"\xff\xd8\xff")
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (240, 320)


def test_encode_jpeg_does_not_upscale() -> None:
    data = encode_jpeg(_frame(120, 160, 120), max_width=512, quality=70)
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (120, 160)


def test_change_detector() -> None:
    detector = FrameChangeDetector(threshold=8.0)
    assert detector.changed(_frame(100))
    detector.accept(_frame(100))
    assert not detector.changed(_frame(103))
    assert detector.changed(_frame(140))


def test_change_detector_compares_against_last_accepted_frame() -> None:
    detector = FrameChangeDetector(threshold=8.0)
    detector.accept(_frame(100))
    # Slow drift is still caught because the reference only moves on accept().
    for value in (104, 107):
        assert not detector.changed(_frame(value))
    assert detector.changed(_frame(110))
