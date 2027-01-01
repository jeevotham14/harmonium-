"""Phase 2 tests for Sa calibration, outlier rejection, manual override, and JSON persistence."""

from __future__ import annotations

import math

import numpy as np
import pytest

from swara import SaCalibrator, SwaraConfig


def test_stable_sa_calibration_with_vibrato_and_outliers() -> None:
    rng = np.random.default_rng(7)
    true_sa = 220.0
    cal = SaCalibrator(SwaraConfig(cal_min_frames=18, cal_max_std_cents=35.0))

    # 35 stable frames with +/- 8 cents vibrato
    for i in range(35):
        vib = 8.0 * math.sin(2.0 * math.pi * i / 12.0) + rng.normal(0.0, 1.5)
        hz = true_sa * (2.0 ** (vib / 1200.0))
        assert cal.add_frame(hz, confidence=0.92, is_voiced=True) is True

    # Inject 3 extreme glitch outliers (should be rejected by MAD filter)
    cal.add_frame(440.0, confidence=0.90, is_voiced=True)
    cal.add_frame(110.0, confidence=0.88, is_voiced=True)
    cal.add_frame(330.0, confidence=0.85, is_voiced=True)

    # Inject low-confidence and unvoiced frames (ignored on ingest)
    assert cal.add_frame(180.0, confidence=0.35, is_voiced=True) is False
    assert cal.add_frame(180.0, confidence=0.99, is_voiced=False) is False

    res = cal.finalize()
    assert res.accepted is True
    assert res.source == "calibrated"
    assert res.sa_hz is not None
    assert abs(1200.0 * math.log2(res.sa_hz / true_sa)) < 5.0
    assert res.kept_count == 35
    assert res.confidence > 0.75


def test_rejects_insufficient_or_unstable_frames() -> None:
    cal = SaCalibrator(SwaraConfig(cal_min_frames=15, cal_max_std_cents=25.0))
    for _ in range(5):
        cal.add_frame(240.0, confidence=0.95, is_voiced=True)
    res_short = cal.finalize()
    assert res_short.accepted is False
    assert res_short.sa_hz is None

    # Now add wildly oscillating pitches (scanning an entire scale instead of holding Sa)
    cal.reset()
    for hz in np.linspace(180.0, 340.0, 30):
        cal.add_frame(float(hz), confidence=0.95, is_voiced=True)
    res_unstable = cal.finalize()
    assert res_unstable.accepted is False
    assert res_unstable.sa_hz is None
    assert res_unstable.std_cents > 25.0


def test_manual_entry_and_save_load_roundtrip(tmp_path) -> None:
    sa_file = tmp_path / "sa_calibration.json"
    cal = SaCalibrator(SwaraConfig(tuning="equal", cal_file=str(sa_file)))

    m_hz = cal.set_manual(261.63)
    assert m_hz.accepted is True and m_hz.source == "manual"
    assert math.isclose(m_hz.sa_hz or 0.0, 261.63, abs_tol=1e-4)

    m_note = cal.set_manual("C#3")
    assert m_note.accepted is True and m_note.note_label == "C#3"
    saved_path = cal.save(sa_file)
    assert saved_path.exists()

    cal2 = SaCalibrator(SwaraConfig(tuning="equal", cal_file=str(sa_file)))
    loaded = cal2.load(sa_file)
    assert loaded.accepted is True and loaded.source == "loaded"
    assert math.isclose(loaded.sa_hz or 0.0, m_note.sa_hz or 0.0, abs_tol=1e-4)

    with pytest.raises(ValueError):
        cal2.set_manual("5")  # out of range
