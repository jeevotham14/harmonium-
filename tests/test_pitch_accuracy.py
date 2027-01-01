"""Measurable pitch accuracy, latency, and algorithm-comparison tests."""

from __future__ import annotations

import math
import time

import numpy as np

from config.pitch_config import AdvancedPitchSettings, HIGH_ACCURACY_48K_PRESET, LOW_LATENCY_PRESET
from config.settings import PitchConfig
from pitch.autocorr_tracker import AutocorrPitchTracker
from pitch.crepe_tracker import CrepePitchTracker, detect_torch_device
from pitch.pitch_detector import UnifiedPitchDetector
from pitch.yin_detector import YinPitchDetector

FREQS_HZ = [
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


def _harmonic_tone(f0_hz: float, sr: int, dur_s: float = 0.40) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float64) / sr
    y = (
        0.35 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.45 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.30 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
    )
    return (0.5 * y / np.max(np.abs(y))).astype(np.float32)


def _measure(factory, sr: int, frame_len: int, hop_len: int) -> dict[str, float]:
    cent_errs, pct_errs, durs_ms = [], [], []
    detected = 0
    total = 0
    octave_errors = 0

    for f0 in FREQS_HZ:
        det = factory()
        y = _harmonic_tone(f0, sr)
        frames = [y[i : i + frame_len] for i in range(0, len(y) - frame_len + 1, hop_len)]
        for idx, fr in enumerate(frames):
            t0 = time.perf_counter()
            est = det.detect(fr, timestamp=idx * (hop_len / sr))
            durs_ms.append((time.perf_counter() - t0) * 1000.0)
            if idx >= max(0, len(frames) - 3):
                total += 1
                if est.voiced and est.f0_hz > 0.0:
                    detected += 1
                    c_err = abs(1200.0 * math.log2(est.f0_hz / f0))
                    if c_err > 600.0:
                        octave_errors += 1
                    cent_errs.append(c_err)
                    pct_errs.append(abs(est.f0_hz - f0) / f0 * 100.0)

    return {
        "det_rate": detected / max(1, total),
        "oct_err_rate": octave_errors / max(1, detected),
        "mean_cents": float(np.mean(cent_errs)) if cent_errs else float("inf"),
        "max_cents": float(np.max(cent_errs)) if cent_errs else float("inf"),
        "mean_pct": float(np.mean(pct_errs)) if pct_errs else float("inf"),
        "mean_ms": float(np.mean(durs_ms)),
    }


def test_presets_are_valid_and_distinct() -> None:
    assert HIGH_ACCURACY_48K_PRESET.sample_rate == 48000
    assert HIGH_ACCURACY_48K_PRESET.frame_length == 4096
    assert HIGH_ACCURACY_48K_PRESET.hop_length == 512
    assert LOW_LATENCY_PRESET.sample_rate == 44100
    assert LOW_LATENCY_PRESET.frame_length == 2048
    assert HIGH_ACCURACY_48K_PRESET.to_pitch_config().fmin_hz == 65.0
    assert HIGH_ACCURACY_48K_PRESET.to_pitch_config().fmax_hz == 1000.0


def test_yin_48k_accuracy_and_realtime_budget() -> None:
    st = AdvancedPitchSettings(algorithm="yin", sample_rate=48000, frame_length=4096, hop_length=512)
    m = _measure(lambda: UnifiedPitchDetector(st), 48000, 4096, 512)
    hop_ms = 512 / 48000 * 1000.0
    assert m["det_rate"] >= 0.99, m
    assert m["oct_err_rate"] == 0.0, m
    assert m["mean_cents"] < 5.0, m
    assert m["max_cents"] < 20.0, m
    assert m["mean_pct"] < 0.5, m
    # Must stay comfortably faster than the hop period (10.67 ms) on CPU
    assert m["mean_ms"] < hop_ms * 0.5, f"Too slow: {m['mean_ms']:.2f} ms vs hop {hop_ms:.2f} ms"


def test_autocorr_baseline_detects_all_12_frequencies() -> None:
    sr, fl, hl = 48000, 4096, 512
    pcfg = PitchConfig(
        frame_size=fl,
        hop_size=hl,
        fmin_hz=65.0,
        fmax_hz=1000.0,
        yin_threshold=0.20,
        silence_rms_threshold=0.003,
        min_confidence=0.65,
    )
    m = _measure(lambda: AutocorrPitchTracker(sr, pcfg), sr, fl, hl)
    assert m["det_rate"] >= 0.95, m
    assert m["mean_cents"] < 15.0, m


def test_yin_vs_raw_yin_unified_preserves_accuracy() -> None:
    sr, fl, hl = 48000, 4096, 512
    pcfg = PitchConfig(
        frame_size=fl,
        hop_size=hl,
        fmin_hz=65.0,
        fmax_hz=1000.0,
        yin_threshold=0.20,
        silence_rms_threshold=0.003,
        min_confidence=0.65,
    )
    m_raw = _measure(lambda: YinPitchDetector(sr, pcfg), sr, fl, hl)
    st = AdvancedPitchSettings(algorithm="yin", sample_rate=sr, frame_length=fl, hop_length=hl)
    m_uni = _measure(lambda: UnifiedPitchDetector(st), sr, fl, hl)
    assert m_uni["det_rate"] >= m_raw["det_rate"] - 0.01
    assert m_uni["oct_err_rate"] <= m_raw["oct_err_rate"]


def test_crepe_graceful_fallback_when_optional_dep_missing() -> None:
    dev = detect_torch_device("auto")
    assert dev in ("cpu", "cuda")
    cfg = PitchConfig(frame_size=2048, hop_size=256, fmin_hz=65.0, fmax_hz=1000.0)
    tracker = CrepePitchTracker(44100, cfg, device="cpu")
    y = _harmonic_tone(261.63, 44100, dur_s=0.1)
    est = tracker.detect(y[:2048], timestamp=0.0)
    assert est.voiced
    assert abs(1200.0 * math.log2(est.f0_hz / 261.63)) < 25.0
