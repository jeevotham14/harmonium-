"""Tests for automatic tonic (Sa) detection and Phase 1->2 pipeline integration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.settings import PitchConfig
from music.swara import SwaraMapper
from music.tonic_detector import TonicDetector
from pitch.pipeline import VocalPitchPipeline


def _cents_err(measured_hz: float, target_hz: float) -> float:
    return abs(1200.0 * math.log2(measured_hz / target_hz))


def test_single_sustained_sa_with_vibrato() -> None:
    sa_true = 240.0
    det = TonicDetector(min_voiced_frames=20, update_interval_frames=10)
    rng = np.random.default_rng(1)

    est = det.current
    for i in range(100):
        # Gentle ±7 cent vocal vibrato around Sa
        vibrato = 7.0 * math.sin(2.0 * np.pi * i / 20.0) + rng.normal(0.0, 1.5)
        f0 = sa_true * (2.0 ** (vibrato / 1200.0))
        est = det.update(f0, confidence=0.95, voiced=True)

    assert est.sa_hz is not None
    assert est.source == "auto"
    assert _cents_err(est.sa_hz, sa_true) < 5.0
    assert est.confidence > 0.35


@pytest.mark.parametrize("sa_true", [138.59, 146.83, 196.0, 220.0, 261.63])
def test_alap_phrase_with_strong_sa_and_pa_avoids_fifth_error(sa_true: float) -> None:
    """Even when Pa is sung heavily alongside Sa, the detector must lock to Sa."""
    det = TonicDetector(min_voiced_frames=20, update_interval_frames=15)

    # Approximate Raag Yaman-like sustained phrase weights (ratio, frame_count)
    phrase = [
        (1.0, 80),           # Sa (resting)
        (15.0 / 16.0, 30),   # Mandra Ni
        (1.0, 60),           # Sa
        (9.0 / 8.0, 40),     # Re
        (5.0 / 4.0, 50),     # Ga
        (45.0 / 32.0, 35),   # Tivra Ma
        (3.0 / 2.0, 80),     # Pa (intentionally EQUAL count to Sa!)
        (5.0 / 3.0, 35),     # Dha
        (15.0 / 8.0, 25),    # Ni
        (1.0, 60),           # Return to Sa
    ]
    est = det.current
    for ratio, count in phrase:
        for i in range(count):
            vib = 4.0 * math.sin(2.0 * np.pi * i / 16.0)
            f0 = sa_true * ratio * (2.0 ** (vib / 1200.0))
            est = det.update(f0, confidence=0.94, voiced=True)

    assert est.sa_hz is not None
    assert _cents_err(est.sa_hz, sa_true) < 10.0, (
        f"Expected Sa={sa_true:.2f} Hz, got {est.sa_hz:.2f} Hz"
    )
    assert est.confidence >= 0.55


def test_unvoiced_and_low_confidence_frames_ignored() -> None:
    det = TonicDetector(min_voiced_frames=10, update_interval_frames=5, min_input_confidence=0.70)
    for _ in range(30):
        det.update(330.0, confidence=0.40, voiced=True)  # too low confidence
        det.update(440.0, confidence=0.99, voiced=False)  # unvoiced
    assert det.current.sa_hz is None
    assert det.current.source == "calibrating"
    assert det.current.voiced_samples == 0


def test_manual_override_and_lock_unlock() -> None:
    det = TonicDetector(min_voiced_frames=10, update_interval_frames=5)
    est = det.set_manual_tonic(146.83)
    assert est.source == "manual"
    assert est.sa_hz == 146.83
    assert est.confidence == 1.0

    # New frames at a totally different pitch must NOT change manual tonic
    for _ in range(40):
        est = det.update(261.63, confidence=0.98, voiced=True)
    assert est.sa_hz == 146.83
    assert est.source == "manual"

    # Unlocking resumes auto detection on accumulated observations
    est = det.unlock()
    assert est.source == "auto"
    assert est.sa_hz is not None
    assert _cents_err(est.sa_hz, 261.63) < 5.0

    # Locking freezes the auto-detected tonic
    locked = det.lock()
    assert locked.source == "locked"
    frozen_hz = locked.sa_hz
    for _ in range(40):
        after = det.update(180.0, confidence=0.99, voiced=True)
    assert after.sa_hz == frozen_hz


def test_end_to_end_pitch_tonic_swara_integration() -> None:
    sr = 44100
    sa_true = 240.0
    pitch_cfg = PitchConfig(frame_size=2048, hop_size=256)
    pipe = VocalPitchPipeline(sr, pitch_cfg)
    tonic_det = TonicDetector(min_voiced_frames=20, update_interval_frames=10)
    mapper = SwaraMapper(tuning="just")

    # Synthesize sustained vocal phrase: Sa -> Pa -> Ga -> Sa
    segments = [
        (sa_true, 0.35),
        (sa_true * 1.5, 0.30),
        (sa_true * 1.25, 0.25),
        (sa_true, 0.30),
    ]
    pieces = []
    phase = 0.0
    for freq, dur in segments:
        n = int(sr * dur)
        dphi = 2.0 * np.pi * freq / float(sr)
        ph = phase + dphi * np.arange(n, dtype=np.float64)
        phase = float(ph[-1] + dphi)
        sig = 0.4 * np.sin(ph) + 0.18 * np.sin(2.0 * ph) + 0.08 * np.sin(3.0 * ph)
        pieces.append(sig.astype(np.float32))
    audio = np.concatenate(pieces)

    detected_swaras: list[str] = []
    for start in range(0, audio.shape[0], 256):
        ests = pipe.push_samples(audio[start : start + 256])
        for e in ests:
            t_est = tonic_det.update(e.f0_hz, e.confidence, e.voiced)
            if e.voiced and t_est.sa_hz is not None:
                detected_swaras.append(mapper.map_frequency(e.f0_hz, t_est.sa_hz).swara)

    assert tonic_det.current.sa_hz is not None
    assert _cents_err(tonic_det.current.sa_hz, sa_true) < 10.0
    assert "S" in detected_swaras
    assert "P" in detected_swaras
    assert "G" in detected_swaras


@pytest.mark.parametrize(
    "raga_name,phrase",
    [
        ("malkauns_no_pa", [(1.0, 100), (6.0 / 5.0, 50), (4.0 / 3.0, 60), (8.0 / 5.0, 40), (9.0 / 5.0, 35), (1.0, 80)]),
        ("bhairav_komal", [(1.0, 90), (16.0 / 15.0, 60), (5.0 / 4.0, 45), (4.0 / 3.0, 40), (3.0 / 2.0, 70), (8.0 / 5.0, 60), (15.0 / 8.0, 35), (1.0, 70)]),
        ("sargam_full_octave", [(1.0, 50), (9.0 / 8.0, 40), (5.0 / 4.0, 40), (4.0 / 3.0, 40), (3.0 / 2.0, 40), (5.0 / 3.0, 40), (15.0 / 8.0, 40), (2.0, 50)]),
    ],
)
@pytest.mark.parametrize("sa_true", [110.0, 146.83, 240.0, 329.63])
def test_tonic_across_ragas_and_vocal_registers(
    raga_name: str,
    phrase: list[tuple[float, int]],
    sa_true: float,
) -> None:
    det = TonicDetector(min_voiced_frames=20, update_interval_frames=20)
    for ratio, count in phrase:
        for i in range(count):
            vib = 4.0 * math.sin(2.0 * math.pi * i / 16.0)
            det.update(sa_true * ratio * (2.0 ** (vib / 1200.0)), confidence=0.94, voiced=True)

    assert det.current.sa_hz is not None
    err = _cents_err(det.current.sa_hz, sa_true)
    assert err < 10.0, f"{raga_name} @ Sa={sa_true}: got {det.current.sa_hz:.2f} Hz ({err:.1f}c)"


def test_sa_to_ga_kan_to_re_preserves_continuous_ornament() -> None:
    """Verify Sa -> (Ga touch) -> Re keeps continuous cents and never snaps to discrete notes."""
    sr = 44100
    sa = 240.0
    pipe = VocalPitchPipeline(sr, PitchConfig(frame_size=2048, hop_size=256))
    mapper = SwaraMapper(tuning="just")

    # Contour: hold Sa (0c), quick rise touching Ga (386c), settle to Re (204c)
    knots_t = [0.0, 0.15, 0.25, 0.35, 0.55]
    knots_c = [0.0, 0.0, 386.31, 203.91, 203.91]
    n = int(sr * 0.55)
    t = np.arange(n, dtype=np.float64) / float(sr)
    cents_curve = np.interp(t, knots_t, knots_c)
    inst_hz = sa * (2.0 ** (cents_curve / 1200.0))
    phase = 2.0 * np.pi * np.cumsum(inst_hz) / float(sr)
    audio = (0.40 * np.sin(phase) + 0.18 * np.sin(2.0 * phase)).astype(np.float32)

    readings = []
    for start in range(0, n, 256):
        for est in pipe.push_samples(audio[start : start + 256]):
            if est.voiced:
                readings.append(mapper.map_frequency(est.f0_hz, sa))

    swaras_seen = {r.swara for r in readings}
    assert {"S", "G", "R"}.issubset(swaras_seen)

    # Confirm intermediate continuous values between Sa and Ga are preserved (not quantized)
    intermediate = [r.cents_from_sa for r in readings if 60.0 < r.cents_from_sa < 160.0]
    assert len(intermediate) >= 2
    assert any(abs(r.deviation_cents) > 5.0 for r in readings)
