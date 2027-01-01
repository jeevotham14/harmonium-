"""Phase 2 tests for SaptakDetector, SwaraTracker hysteresis, meend, vibrato, and silence."""

from __future__ import annotations

import math

import numpy as np
import pytest

from swara import SaptakDetector, SwaraConfig, SwaraTracker


@pytest.mark.parametrize("sa_hz", [146.83, 220.0, 261.63])
def test_mandra_madhya_tara_saptaks_and_boundaries(sa_hz: float) -> None:
    det = SaptakDetector()
    assert det.detect(sa_hz * 0.5, sa_hz) == (-1, "Mandra")
    assert det.detect(sa_hz * 0.75, sa_hz) == (-1, "Mandra")    # Mandra Pa
    assert det.detect(sa_hz * 1.0, sa_hz) == (0, "Madhya")
    assert det.detect(sa_hz * 1.5, sa_hz) == (0, "Madhya")      # Madhya Pa
    assert det.detect(sa_hz * 2.0, sa_hz) == (1, "Tara")
    assert det.detect(sa_hz * 3.0, sa_hz) == (1, "Tara")        # Tara Pa

    # Boundary: 1190 cents above Sa is Tara Sa (-10 cents), NOT Madhya Sa!
    near_taar_sa = sa_hz * (2.0 ** (1190.0 / 1200.0))
    assert det.detect(near_taar_sa, sa_hz) == (1, "Tara")

    # Boundary: 20 cents flat of Madhya Sa is still Madhya Sa (-20 cents), NOT Mandra Ni
    just_flat_sa = sa_hz * (2.0 ** (-20.0 / 1200.0))
    assert det.detect(just_flat_sa, sa_hz) == (0, "Madhya")


def test_vibrato_near_midpoint_does_not_flicker_swaras() -> None:
    sa_hz = 240.0
    tracker = SwaraTracker(sa_hz, SwaraConfig(tuning="equal", hysteresis_cents=20.0, switch_confirm_frames=2))

    # Start solidly on Shuddha Ga (400 cents)
    for i in range(5):
        r = tracker.update(sa_hz * (2.0 ** (400.0 / 1200.0)), 0.94, True, timestamp=i * 0.01)
        assert r.swara == "Ga" and r.swara_type == "Shuddha"

    # Oscillate around 445..457 cents (straddling 450c boundary between Ga & Ma)
    seen_swaras = set()
    for i in range(20):
        c = 450.0 + 7.0 * math.sin(2.0 * math.pi * i / 6.0)
        hz = sa_hz * (2.0 ** (c / 1200.0))
        r = tracker.update(hz, 0.92, True, timestamp=(5 + i) * 0.01)
        seen_swaras.add(r.symbol)
        # Continuous frequency is NEVER snapped
        assert math.isclose(r.frequency_hz, hz, rel_tol=1e-9)

    assert seen_swaras == {"G"}, f"Hysteresis failed; flickered across {seen_swaras}"


def test_meend_glide_reports_gliding_and_preserves_intermediate_hz() -> None:
    sa_hz = 261.63
    tracker = SwaraTracker(sa_hz, SwaraConfig(tuning="equal", switch_confirm_frames=2))
    # Smooth 0.4s meend from Sa (0c) to Pa (700c)
    cents_curve = np.linspace(0.0, 700.0, 40)
    results = [
        tracker.update(sa_hz * (2.0 ** (float(c) / 1200.0)), 0.95, True, timestamp=i * 0.01)
        for i, c in enumerate(cents_curve)
    ]
    assert results[0].swara == "Sa"
    assert results[-1].swara == "Pa"
    assert any(r.pitch_stability == "GLIDING" for r in results[10:])
    assert any(100.0 < r.cents_from_sa < 600.0 for r in results)


def test_sudden_transition_tracks_all_swaras_without_locking() -> None:
    sa_hz = 220.0
    tracker = SwaraTracker(sa_hz, SwaraConfig(tuning="equal", switch_confirm_frames=2))
    seq = [0.0, 200.0, 400.0, 500.0, 600.0, 700.0, 900.0, 1100.0, 1200.0]
    expected = ["S", "R", "G", "m", "M", "P", "D", "N", "S'"]
    seen = []
    t = 0.0
    for c in seq:
        hz = sa_hz * (2.0 ** (c / 1200.0))
        for _ in range(4):
            r = tracker.update(hz, 0.95, True, timestamp=t)
            t += 0.01
        seen.append(r.display_symbol)
    assert seen == expected


def test_silence_noisy_and_low_confidence_produce_no_false_swaras() -> None:
    sa_hz = 240.0
    tracker = SwaraTracker(sa_hz, SwaraConfig(tuning="equal", min_confidence=0.60))

    # First establish a valid swara
    r0 = tracker.update(sa_hz * 1.5, 0.95, True, timestamp=0.0)
    assert r0.swara == "Pa"

    # Low-confidence noisy reading clears immediately
    r_low = tracker.update(310.0, 0.35, True, timestamp=0.02)
    assert r_low.is_voiced is False and r_low.swara == "---" and r_low.pitch_stability == "SILENT"

    # Silence clears cleanly
    r_sil = tracker.update(0.0, 0.0, False, timestamp=0.04)
    assert r_sil.is_voiced is False and r_sil.swara == "---"

    # Updating Sa remaps subsequent notes immediately
    tracker.set_sa(360.0)
    r_after = tracker.update(360.0, 0.95, True, timestamp=0.06)
    assert r_after.swara == "Sa" and r_after.saptak == "Madhya"
