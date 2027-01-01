"""Phase 2 tests for HindustaniSwaraMapper across all 12 swaras and multiple tonics."""

from __future__ import annotations

import math

import pytest

from swara import (
    HindustaniSwaraMapper,
    SWARA_TABLE,
    SwaraConfig,
    format_live_swara_line,
)


@pytest.mark.parametrize("sa_hz", [138.59, 196.0, 220.0, 240.0, 261.63, 329.63])
def test_all_12_swaras_equal_temperament_across_tonics(sa_hz: float) -> None:
    mapper = HindustaniSwaraMapper(SwaraConfig(tuning="equal"))
    for idx, (sym, name, swara_type, et_cents, _) in enumerate(SWARA_TABLE):
        freq = sa_hz * (2.0 ** (et_cents / 1200.0))
        res = mapper.map_frequency(freq, sa_hz, confidence=0.95)
        assert res.is_voiced is True
        assert res.swara_index == idx
        assert res.symbol == sym
        assert res.swara == name
        assert res.swara_type == swara_type
        assert res.saptak == "Madhya"
        assert res.saptak_index == 0
        assert math.isclose(res.ratio_to_sa, freq / sa_hz, rel_tol=1e-9)
        assert math.isclose(res.semitone_distance, idx, abs_tol=1e-6)
        assert abs(res.deviation_cents) < 1e-5
        assert res.frequency_hz == freq  # Continuous Hz preserved, never quantized


def test_just_intonation_and_custom_tuning_tables() -> None:
    sa_hz = 240.0
    ji_mapper = HindustaniSwaraMapper(SwaraConfig(tuning="just"))
    # Just Shuddha Ga = 5/4 (386.31 cents)
    ga_just = sa_hz * 1.25
    r_ji = ji_mapper.map_frequency(ga_just, sa_hz)
    assert r_ji.swara == "Ga" and r_ji.swara_type == "Shuddha"
    assert abs(r_ji.deviation_cents) < 0.05

    # Custom tuning table shifting Komal Ga to 316 cents
    custom = (0.0, 112.0, 204.0, 316.0, 386.0, 498.0, 590.0, 702.0, 814.0, 884.0, 1018.0, 1088.0)
    custom_mapper = HindustaniSwaraMapper(SwaraConfig(tuning="custom", custom_cents=custom))
    ga_komal = sa_hz * (2.0 ** (316.0 / 1200.0))
    r_c = custom_mapper.map_frequency(ga_komal, sa_hz)
    assert r_c.swara == "Ga" and r_c.swara_type == "Komal"
    assert abs(r_c.deviation_cents) < 0.01


def test_changing_sa_remaps_same_physical_frequency() -> None:
    mapper = HindustaniSwaraMapper(SwaraConfig(tuning="equal"))
    freq = 293.6648  # D4

    # When Sa = C4 (261.63 Hz), D4 is Shuddha Re
    r_c = mapper.map_frequency(freq, 261.6256)
    assert r_c.swara == "Re" and r_c.swara_type == "Shuddha" and abs(r_c.deviation_cents) < 0.2

    # When Sa = D4 (293.66 Hz), D4 is Sa!
    r_d = mapper.map_frequency(freq, 293.6648)
    assert r_d.swara == "Sa" and r_d.swara_type == "Shuddha" and abs(r_d.deviation_cents) < 0.2

    # When Sa = G3 (196.00 Hz), D4 is Pa!
    r_g = mapper.map_frequency(freq, 195.9977)
    assert r_g.swara == "Pa" and r_g.swara_type == "Shuddha" and abs(r_g.deviation_cents) < 2.5


def test_detuned_note_preserves_continuous_deviation() -> None:
    mapper = HindustaniSwaraMapper(SwaraConfig(tuning="equal"))
    sa_hz = 261.63
    # Re (200 cents) sung +22.5 cents sharp
    detuned_re = sa_hz * (2.0 ** ((200.0 + 22.5) / 1200.0))
    res = mapper.map_frequency(detuned_re, sa_hz, raw_frequency_hz=detuned_re)
    assert res.swara == "Re" and res.swara_type == "Shuddha"
    assert res.frequency_hz == detuned_re
    assert math.isclose(res.deviation_cents, 22.5, abs_tol=0.05)


def test_live_display_line_format() -> None:
    mapper = HindustaniSwaraMapper(SwaraConfig(tuning="equal"))
    res = mapper.map_frequency(293.6648, 261.6256, confidence=0.94)
    line = format_live_swara_line(res)
    assert "Frequency: 293.66 Hz" in line
    assert "Swara: Re" in line
    assert "Type: Shuddha" in line
    assert "Saptak: Madhya" in line
    assert "Sa: 261.63 Hz" in line
    assert "Deviation: 0 cents" in line
