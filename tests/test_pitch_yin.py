"""Tests for FFT-accelerated YIN pitch detection and confidence estimation."""

from __future__ import annotations

import numpy as np
import pytest

from config.settings import PitchConfig
from pitch.yin_detector import YinPitchDetector


def _make_harmonic_signal(sr: int, n: int, f0_hz: float, noise_std: float = 0.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = (
        0.40 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.22 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t + 0.3)
        + 0.12 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t + 0.9)
    )
    if noise_std > 0.0:
        rng = np.random.default_rng(123)
        sig += noise_std * rng.standard_normal(n)
    return sig.astype(np.float32)


def _bruteforce_cmnd(x: np.ndarray, window_size: int, tau_max: int) -> np.ndarray:
    diff = np.zeros(tau_max + 1, dtype=np.float64)
    for tau in range(1, tau_max + 1):
        delta = x[:window_size] - x[tau : tau + window_size]
        diff[tau] = np.dot(delta, delta)
    cmnd = np.ones(tau_max + 1, dtype=np.float64)
    running = 0.0
    for tau in range(1, tau_max + 1):
        running += diff[tau]
        cmnd[tau] = diff[tau] * tau / running if running > 1e-18 else 1.0
    return cmnd


def test_fft_cmnd_matches_bruteforce_yin() -> None:
    sr = 44100
    cfg = PitchConfig(frame_size=512, hop_size=128, fmin_hz=200.0, fmax_hz=1200.0)
    det = YinPitchDetector(sr, cfg)
    sig = _make_harmonic_signal(sr, cfg.frame_size, 330.0, noise_std=0.01).astype(np.float64)
    sig -= np.mean(sig)

    fft_cmnd = det._compute_cmnd(sig)
    ref_cmnd = _bruteforce_cmnd(sig, det.window_size, det.tau_max)
    np.testing.assert_allclose(fft_cmnd, ref_cmnd, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "target_hz",
    [82.41, 110.0, 146.83, 196.0, 220.0, 261.63, 329.63, 440.0, 587.33, 880.0],
)
def test_harmonic_pitch_accuracy_and_confidence(target_hz: float) -> None:
    sr = 44100
    cfg = PitchConfig()
    det = YinPitchDetector(sr, cfg)
    frame = _make_harmonic_signal(sr, cfg.frame_size, target_hz, noise_std=0.005)
    est = det.detect(frame, timestamp=12.34)

    assert est.voiced is True
    assert est.confidence >= 0.90
    assert est.timestamp == 12.34
    cents_err = abs(1200.0 * np.log2(est.f0_hz / target_hz))
    assert cents_err < 5.0, f"Expected {target_hz} Hz, got {est.f0_hz} Hz ({cents_err:.2f} cents)"


def test_dc_offset_is_removed() -> None:
    sr = 44100
    cfg = PitchConfig(remove_dc=True)
    det = YinPitchDetector(sr, cfg)
    frame = _make_harmonic_signal(sr, cfg.frame_size, 240.0) + np.float32(0.5)
    est = det.detect(frame)

    assert est.voiced is True
    assert abs(1200.0 * np.log2(est.f0_hz / 240.0)) < 5.0


def test_silence_returns_unvoiced_zero_confidence() -> None:
    sr = 44100
    cfg = PitchConfig()
    det = YinPitchDetector(sr, cfg)
    est = det.detect(np.zeros(cfg.frame_size, dtype=np.float32))

    assert est.voiced is False
    assert est.f0_hz == 0.0
    assert est.confidence == 0.0


def test_white_noise_returns_unvoiced_low_confidence() -> None:
    sr = 44100
    cfg = PitchConfig()
    det = YinPitchDetector(sr, cfg)
    rng = np.random.default_rng(7)
    noise = (0.15 * rng.standard_normal(cfg.frame_size)).astype(np.float32)
    est = det.detect(noise)

    assert est.voiced is False
    assert est.f0_hz == 0.0
    assert est.confidence < 0.50


def test_continuous_meend_glide_is_not_quantized() -> None:
    sr = 44100
    cfg = PitchConfig(frame_size=2048, hop_size=256)
    det = YinPitchDetector(sr, cfg)

    # Smooth linear glide (meend) from Sa (240 Hz) to Re (270 Hz) over 0.4 s
    dur = 0.4
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / float(sr)
    f_start, f_end = 240.0, 270.0
    inst_freq = f_start + (f_end - f_start) * (t / dur)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)
    sig = (0.4 * np.sin(phase) + 0.15 * np.sin(2.0 * phase)).astype(np.float32)

    measured: list[float] = []
    for start in range(0, n - cfg.frame_size + 1, cfg.hop_size * 4):
        est = det.detect(sig[start : start + cfg.frame_size])
        assert est.voiced
        measured.append(est.f0_hz)

    # Must rise monotonically and take intermediate continuous values (not snapped to 240/270)
    assert measured[-1] > measured[0] + 20.0
    assert all(b >= a - 0.5 for a, b in zip(measured, measured[1:]))
    intermediate = [f for f in measured if 246.0 < f < 264.0]
    assert len(intermediate) >= 3


def test_non_finite_frame_returns_unvoiced_safely() -> None:
    cfg = PitchConfig()
    det = YinPitchDetector(44100, cfg)
    bad = np.zeros(cfg.frame_size, dtype=np.float32)
    bad[10] = np.nan
    est = det.detect(bad)
    assert est.voiced is False
    assert est.f0_hz == 0.0
    assert est.confidence == 0.0
