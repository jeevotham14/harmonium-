"""Synthetic multi-octave pitch detection tests across 65 Hz .. 987.77 Hz.

Covers pure sine waves, harmonic-rich voice-like signals, noisy signals, vibrato,
frequency transitions, silence recovery, and absence of first-note locking.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.pitch_config import AdvancedPitchSettings
from pitch.pitch_detector import UnifiedPitchDetector

REQUIRED_FREQS_HZ = [
    65.0,
    82.41,
    110.0,
    146.83,
    196.0,
    261.63,
    329.63,
    440.0,
    523.25,
    659.25,
    880.0,
    987.77,
]

SR = 48000
FRAME_LEN = 4096
HOP_LEN = 512


def _make_detector(algo: str = "yin") -> UnifiedPitchDetector:
    return UnifiedPitchDetector(
        AdvancedPitchSettings(
            algorithm=algo,  # type: ignore[arg-type]
            sample_rate=SR,
            frame_length=FRAME_LEN,
            hop_length=HOP_LEN,
            fmin_hz=65.0,
            fmax_hz=1000.0,
            yin_threshold=0.20,
            rms_threshold=0.003,
            confidence_threshold=0.65,
        )
    )


def _synth_tone(
    f0_hz: float,
    dur_s: float = 0.40,
    mode: str = "sine",
    seed: int = 0,
) -> np.ndarray:
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    if mode == "sine":
        y = 0.5 * np.sin(2.0 * np.pi * f0_hz * t)
    elif mode == "harmonic":
        y = (
            0.35 * np.sin(2.0 * np.pi * f0_hz * t)
            + 0.45 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
            + 0.30 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
            + 0.15 * np.sin(2.0 * np.pi * 4.0 * f0_hz * t)
        )
        y = 0.5 * y / np.max(np.abs(y))
    elif mode == "noisy":
        rng = np.random.default_rng(seed)
        y = (
            0.40 * np.sin(2.0 * np.pi * f0_hz * t)
            + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
            + rng.normal(0.0, 0.035, size=t.shape)
        )
    else:
        raise ValueError(mode)
    return y.astype(np.float32)


def _run_frames(det: UnifiedPitchDetector, signal: np.ndarray, t0: float = 0.0):
    results = []
    for idx, start in enumerate(range(0, len(signal) - FRAME_LEN + 1, HOP_LEN)):
        ts = t0 + idx * (HOP_LEN / SR)
        results.append(det.detect_result(signal[start : start + FRAME_LEN], timestamp=ts))
    return results


@pytest.mark.parametrize("f0_hz", REQUIRED_FREQS_HZ)
def test_pure_sine_all_required_frequencies(f0_hz: float) -> None:
    det = _make_detector("yin")
    res = _run_frames(det, _synth_tone(f0_hz, mode="sine"))
    tail = [r for r in res[-4:] if r.is_voiced]
    assert tail, f"No voiced detection for pure sine {f0_hz} Hz"
    est = float(np.median([r.frequency_hz for r in tail]))
    cents_err = abs(1200.0 * math.log2(est / f0_hz))
    assert cents_err < 15.0, f"{f0_hz} Hz -> {est:.2f} Hz ({cents_err:.1f} cents)"


@pytest.mark.parametrize("f0_hz", REQUIRED_FREQS_HZ)
def test_harmonic_rich_all_required_frequencies(f0_hz: float) -> None:
    det = _make_detector("yin")
    res = _run_frames(det, _synth_tone(f0_hz, mode="harmonic"))
    tail = [r for r in res[-4:] if r.is_voiced]
    assert tail, f"No voiced detection for harmonic signal {f0_hz} Hz"
    est = float(np.median([r.frequency_hz for r in tail]))
    cents_err = abs(1200.0 * math.log2(est / f0_hz))
    assert cents_err < 20.0, f"{f0_hz} Hz -> {est:.2f} Hz ({cents_err:.1f} cents)"


@pytest.mark.parametrize("f0_hz", REQUIRED_FREQS_HZ)
def test_noisy_signal_all_required_frequencies(f0_hz: float) -> None:
    det = _make_detector("yin")
    res = _run_frames(det, _synth_tone(f0_hz, mode="noisy", seed=int(f0_hz)))
    tail = [r for r in res[-4:] if r.is_voiced]
    assert tail, f"No voiced detection for noisy signal {f0_hz} Hz"
    est = float(np.median([r.frequency_hz for r in tail]))
    cents_err = abs(1200.0 * math.log2(est / f0_hz))
    assert cents_err < 25.0, f"{f0_hz} Hz -> {est:.2f} Hz ({cents_err:.1f} cents)"


def test_vibrato_tracking_not_flattened() -> None:
    det = _make_detector("yin")
    dur = 0.8
    t = np.arange(int(SR * dur), dtype=np.float64) / SR
    # 5.5 Hz vibrato, +/- 35 cents around 261.63 Hz (C4)
    f_inst = 261.63 * (2.0 ** ((35.0 * np.sin(2.0 * np.pi * 5.5 * t)) / 1200.0))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / SR
    y = (0.45 * np.sin(phase) + 0.25 * np.sin(2.0 * phase)).astype(np.float32)

    res = _run_frames(det, y)
    voiced = [r.frequency_hz for r in res[5:] if r.is_voiced]
    assert len(voiced) > 20
    spread_cents = 1200.0 * math.log2(max(voiced) / min(voiced))
    assert spread_cents > 25.0, f"Vibrato excessively flattened: {spread_cents:.1f} cents"


def test_no_first_note_lock_and_multi_octave_transitions() -> None:
    det = _make_detector("yin")
    sequence = [110.0, 196.0, 261.63, 440.0, 659.25, 146.83]
    chunks = [_synth_tone(f, dur_s=0.35, mode="harmonic") for f in sequence]
    full = np.concatenate(chunks)
    res = _run_frames(det, full)

    seg_len = int(0.35 * SR)
    for idx, expected_hz in enumerate(sequence):
        t_start = idx * 0.35 + 0.16
        t_end = (idx + 1) * 0.35 - 0.03
        vals = [r.frequency_hz for r in res if r.is_voiced and t_start <= r.timestamp <= t_end]
        assert vals, f"Missed transition note {expected_hz} Hz (segment {idx})"
        med = float(np.median(vals))
        cents = abs(1200.0 * math.log2(med / expected_hz))
        assert cents < 30.0, f"Segment {idx}: expected {expected_hz}, got {med:.2f} ({cents:.1f} cents)"
    assert seg_len > FRAME_LEN


def test_recovery_after_silence() -> None:
    det = _make_detector("yin")
    a = _synth_tone(196.0, dur_s=0.30, mode="harmonic")
    sil = np.zeros(int(SR * 0.35), dtype=np.float32)
    b = _synth_tone(523.25, dur_s=0.35, mode="harmonic")
    full = np.concatenate([a, sil, b])
    res = _run_frames(det, full)

    # Silence is [0.30, 0.65]. With a 4096-sample (85.3 ms) window starting at `timestamp`,
    # frames in [0.32, 0.55] lie strictly inside the silent region without overlapping tone b.
    sil_voiced = [r for r in res if 0.32 <= r.timestamp <= 0.55 and r.is_voiced]
    assert not sil_voiced, f"False positives during silence: {[r.frequency_hz for r in sil_voiced]}"

    after_vals = [r.frequency_hz for r in res if r.timestamp >= 0.78 and r.is_voiced]
    assert after_vals, "Detector failed to recover after silence"
    med = float(np.median(after_vals))
    assert abs(1200.0 * math.log2(med / 523.25)) < 25.0


def test_pitch_result_fields_and_saptak_classification() -> None:
    det = _make_detector("yin")
    for hz, expected_saptak in [
        (110.0, "Mandra Saptak"),
        (261.63, "Madhya Saptak"),
        (523.25, "Tara Saptak"),
    ]:
        det.reset()
        res = _run_frames(det, _synth_tone(hz, dur_s=0.25, mode="sine"))
        r = res[-1]
        assert r.is_voiced is True
        assert r.octave_saptak == expected_saptak
        assert r.midi_note > 0
        assert r.note != "---"
        assert 0.0 <= r.confidence <= 1.0
        assert r.raw_frequency_hz > 0.0
        assert r.rms > 0.0
