"""Phrase cutting and noise calibration on synthetic audio (no microphone needed)."""

import numpy as np

from body.audio.microphone import (
    BLOCK_SECONDS,
    PhraseSegmenter,
    _candidate_sample_rates,
    block_level,
    calibrate_threshold,
)

_BLOCK_SAMPLES = 1600  # 0.1 s at 16 kHz


def _block(amplitude: int) -> bytes:
    return np.full(_BLOCK_SAMPLES, amplitude, dtype=np.int16).tobytes()


_SILENCE = _block(0)
_SPEECH = _block(4000)


def _segmenter(**overrides: float) -> PhraseSegmenter:
    return PhraseSegmenter(threshold=1000.0, block_seconds=BLOCK_SECONDS, **overrides)


def test_block_level_is_rms() -> None:
    assert block_level(_SILENCE) == 0.0
    assert abs(block_level(_block(300)) - 300.0) < 0.01


def test_calibrate_threshold_uses_noise_with_a_floor() -> None:
    assert calibrate_threshold([]) == 300.0
    assert calibrate_threshold([10.0, 20.0, 30.0]) == 300.0
    assert calibrate_threshold([500.0, 600.0, 700.0]) == 1800.0


def test_phrase_is_returned_after_silence() -> None:
    segmenter = _segmenter()
    results = [segmenter.feed(_SILENCE) for _ in range(3)]
    results += [segmenter.feed(_SPEECH) for _ in range(6)]
    phrase = None
    for _ in range(10):
        out = segmenter.feed(_SILENCE)
        if out is not None:
            phrase = out
            break
    assert results == [None] * 9
    assert phrase is not None
    assert len(phrase) > 6 * _BLOCK_SAMPLES * 2  # speech plus the pre-roll and trailing silence


def test_short_click_is_ignored() -> None:
    segmenter = _segmenter()
    assert segmenter.feed(_SPEECH) is None
    for _ in range(12):
        assert segmenter.feed(_SILENCE) is None


def test_very_long_speech_is_cut_at_the_maximum() -> None:
    segmenter = _segmenter(max_phrase_seconds=1.0)
    outputs = [segmenter.feed(_SPEECH) for _ in range(12)]
    assert any(out is not None for out in outputs)


def test_candidate_sample_rates_includes_device_default_and_fallbacks() -> None:
    class _FakeSD:
        def query_devices(self, _device: object, _kind: str) -> dict[str, float]:
            return {"default_samplerate": 44100.0}

    rates = _candidate_sample_rates(_FakeSD(), None, 16000)
    assert rates[:3] == [16000, 44100, 48000]
    assert len(rates) == len(set(rates))
