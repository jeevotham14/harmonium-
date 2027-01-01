"""Tests for harmonic confusion and octave error correction."""

from __future__ import annotations

import math

import numpy as np

from config.pitch_config import AdvancedPitchSettings
from pitch.octave_corrector import OctaveCorrector
from pitch.pitch_detector import UnifiedPitchDetector

SR = 48000
FRAME_LEN = 4096
HOP_LEN = 512


def _make_frame(components: list[tuple[float, float]], n: int = FRAME_LEN) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / SR
    y = np.zeros(n, dtype=np.float64)
    for freq, amp in components:
        y += amp * np.sin(2.0 * np.pi * freq * t)
    return y.astype(np.float32)


def test_corrector_recovers_220hz_from_2x_harmonic_lock() -> None:
    corr = OctaveCorrector(sample_rate=SR, fmin_hz=65.0, fmax_hz=1000.0)
    # 220 Hz fundamental is weaker than 440 Hz and 660 Hz overtones
    frame = _make_frame([(220.0, 0.25), (440.0, 0.65), (660.0, 0.50)])
    hz, changed = corr.correct(440.0, confidence=0.80, frame=frame)
    assert changed is True
    assert abs(hz - 220.0) < 2.0


def test_corrector_recovers_220hz_from_3x_harmonic_lock() -> None:
    corr = OctaveCorrector(sample_rate=SR, fmin_hz=65.0, fmax_hz=1000.0)
    frame = _make_frame([(220.0, 0.25), (440.0, 0.45), (660.0, 0.70)])
    hz, changed = corr.correct(660.0, confidence=0.80, frame=frame)
    assert changed is True
    assert abs(hz - 220.0) < 2.0


def test_corrector_does_not_force_shift_without_evidence() -> None:
    corr = OctaveCorrector(sample_rate=SR, fmin_hz=65.0, fmax_hz=1000.0)
    # Pure 440 Hz sine: no 220 Hz or 146.7 Hz energy exists
    frame = _make_frame([(440.0, 0.5)])
    hz, changed = corr.correct(440.0, confidence=0.92, frame=frame)
    assert changed is False
    assert abs(hz - 440.0) < 0.01


def test_corrector_fixes_isolated_temporal_octave_glitch() -> None:
    corr = OctaveCorrector(sample_rate=SR, fmin_hz=65.0, fmax_hz=1000.0)
    # Seed settled pitch history at 220 Hz
    for _ in range(4):
        corr.correct(220.0, confidence=0.95, frame=None)
    # Isolated low-confidence 2x jump to 440 Hz with no spectral contradiction
    hz_hi, ch_hi = corr.correct(440.0, confidence=0.72, frame=None)
    assert ch_hi is True
    assert abs(hz_hi - 220.0) < 1.0
    # Isolated low-confidence 0.5x jump to 110 Hz
    hz_lo, ch_lo = corr.correct(110.0, confidence=0.72, frame=None)
    assert ch_lo is True
    assert abs(hz_lo - 220.0) < 1.0


def test_corrector_allows_confident_intentional_octave_leap() -> None:
    corr = OctaveCorrector(sample_rate=SR, fmin_hz=65.0, fmax_hz=1000.0)
    for _ in range(4):
        corr.correct(220.0, confidence=0.95, frame=None)
    frame_440 = _make_frame([(440.0, 0.6)])
    hz, ch = corr.correct(440.0, confidence=0.98, frame=frame_440)
    assert ch is False
    assert abs(hz - 440.0) < 0.01


def test_unified_detector_tracks_220hz_with_dominant_overtones() -> None:
    det = UnifiedPitchDetector(
        AdvancedPitchSettings(algorithm="yin", sample_rate=SR, frame_length=FRAME_LEN, hop_length=HOP_LEN)
    )
    t = np.arange(int(SR * 0.45), dtype=np.float64) / SR
    y = (
        0.20 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.65 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.55 * np.sin(2.0 * np.pi * 660.0 * t)
    ).astype(np.float32)

    tail = []
    for idx, i in enumerate(range(0, len(y) - FRAME_LEN + 1, HOP_LEN)):
        r = det.detect_result(y[i : i + FRAME_LEN], timestamp=idx * (HOP_LEN / SR))
        if idx >= 10:
            tail.append(r)

    voiced = [r.frequency_hz for r in tail if r.is_voiced]
    assert voiced
    med = float(np.median(voiced))
    cents = abs(1200.0 * math.log2(med / 220.0))
    assert cents < 20.0, f"Misread 220 Hz voice-like harmonic signal as {med:.2f} Hz ({cents:.1f} cents)"
