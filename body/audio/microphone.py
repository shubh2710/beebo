"""Microphone input and phrase cutting. Runs only on the voice listener thread.

The microphone delivers small blocks of 16-bit mono PCM. `PhraseSegmenter` keeps the blocks
that are loud enough and returns one phrase once the speaker goes quiet. Only whole phrases
are sent to speech recognition, so silence does not cost network calls.
"""

from __future__ import annotations

import logging
import queue
from collections import deque
from collections.abc import Sequence
from statistics import median
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.1
_MIN_THRESHOLD = 300.0
_NOISE_MULTIPLIER = 3.0


def block_level(block: bytes) -> float:
    """Loudness of one block (root mean square of the 16-bit samples)."""

    samples = np.frombuffer(block, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


def calibrate_threshold(levels: Sequence[float]) -> float:
    """Speech threshold from ambient levels: a few times the median room noise."""

    if not levels:
        return _MIN_THRESHOLD
    return max(_MIN_THRESHOLD, median(levels) * _NOISE_MULTIPLIER)


class PhraseSegmenter:
    """Turns a stream of audio blocks into phrases (PCM bytes)."""

    def __init__(
        self,
        threshold: float,
        block_seconds: float = BLOCK_SECONDS,
        pre_roll_seconds: float = 0.3,
        end_silence_seconds: float = 0.8,
        min_speech_seconds: float = 0.4,
        max_phrase_seconds: float = 8.0,
    ) -> None:
        self._threshold = threshold
        self._block_seconds = block_seconds
        self._pre_roll: deque[bytes] = deque(maxlen=max(1, round(pre_roll_seconds / block_seconds)))
        self._end_silence_blocks = max(1, round(end_silence_seconds / block_seconds))
        self._min_speech_blocks = max(1, round(min_speech_seconds / block_seconds))
        self._max_blocks = max(1, round(max_phrase_seconds / block_seconds))
        self._frames: list[bytes] = []
        self._speech_blocks = 0
        self._silent_blocks = 0
        self._in_phrase = False

    @property
    def in_phrase(self) -> bool:
        return self._in_phrase

    def feed(self, block: bytes) -> bytes | None:
        """Add one block. Returns the finished phrase's PCM bytes, or None."""

        loud = block_level(block) >= self._threshold
        if not self._in_phrase:
            self._pre_roll.append(block)
            if loud:
                self._in_phrase = True
                self._frames = list(self._pre_roll)
                self._pre_roll.clear()
                self._speech_blocks = 1
                self._silent_blocks = 0
            return None

        self._frames.append(block)
        if loud:
            self._speech_blocks += 1
            self._silent_blocks = 0
        else:
            self._silent_blocks += 1

        ended = self._silent_blocks >= self._end_silence_blocks
        too_long = len(self._frames) >= self._max_blocks
        if not (ended or too_long):
            return None

        frames, speech_blocks = self._frames, self._speech_blocks
        self._reset()
        if speech_blocks < self._min_speech_blocks:
            return None
        return b"".join(frames)

    def _reset(self) -> None:
        self._frames = []
        self._speech_blocks = 0
        self._silent_blocks = 0
        self._in_phrase = False


class Microphone:
    """The default (or chosen) input device, read in blocks. Use as a context manager."""

    def __init__(self, device: str = "", sample_rate: int = SAMPLE_RATE) -> None:
        self._device: int | str | None = _parse_device(device)
        self._sample_rate = sample_rate
        self._blocksize = int(sample_rate * BLOCK_SECONDS)
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=600)
        self._stream: Any = None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def __enter__(self) -> Microphone:
        import sounddevice as sd  # lazy: only needed when listening is enabled

        candidates = _candidate_sample_rates(sd, self._device, self._sample_rate)
        last_exc: Exception | None = None
        for rate in candidates:
            blocksize = int(rate * BLOCK_SECONDS)
            try:
                stream = sd.InputStream(
                    samplerate=rate,
                    channels=1,
                    dtype="int16",
                    blocksize=blocksize,
                    device=self._device,
                    callback=self._on_audio,
                )
                stream.start()
            except Exception as exc:
                last_exc = exc
                logger.debug("[LISTEN] sample rate %d Hz rejected (%s); trying next", rate, exc)
                continue
            if rate != self._sample_rate:
                logger.info(
                    "[LISTEN] microphone does not support %d Hz; using %d Hz instead",
                    self._sample_rate,
                    rate,
                )
            self._sample_rate = rate
            self._blocksize = blocksize
            self._stream = stream
            return self
        assert last_exc is not None
        raise last_exc

    def __exit__(self, *_exc: object) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _on_audio(self, indata: Any, _frames: int, _time: Any, _status: Any) -> None:
        try:
            self._queue.put_nowait(indata.tobytes())
        except queue.Full:
            pass  # recognition is behind; dropping audio beats growing memory

    def read(self, timeout: float) -> bytes | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self) -> None:
        """Throw away queued audio (used while BEEBO itself is speaking)."""

        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return


def _candidate_sample_rates(
    sd: Any, device: int | str | None, preferred: int
) -> list[int]:
    """Ordered sample rates to try: preferred first, then device default, then common USB rates."""

    rates: list[int] = [preferred]
    try:
        info = sd.query_devices(device, "input")
        default_rate = int(round(float(info.get("default_samplerate", 0))))
        if default_rate > 0 and default_rate not in rates:
            rates.append(default_rate)
    except Exception:
        pass
    for fallback in (48000, 44100, 32000, 16000):
        if fallback not in rates:
            rates.append(fallback)
    return rates


def _parse_device(device: str) -> int | str | None:
    cleaned = device.strip()
    if not cleaned:
        return None
    return int(cleaned) if cleaned.isdigit() else cleaned
