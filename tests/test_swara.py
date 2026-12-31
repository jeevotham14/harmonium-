"""Tests for Hindustani swara mapping, saptak boundaries, and tonic parsing."""

from __future__ import annotations

import math

import pytest

from music.swara import (
    SWARA_DEFINITIONS,
    SwaraMapper,
    hz_to_western_note,
    parse_tonic_spec,
)


def test_all_12_swaras_just_and_equal() -> None:
    sa = 240.0
    for tuning, col in (("equal", 2), ("just", 3)):
        mapper = SwaraMapper(tuning=tuning)
        for sym, _, et_c, ji_c in SWARA_DEFINITIONS:
            target_c = ji_c if tuning == "just" else et_c
            freq = sa * (2.0 ** (target_c / 1200.0))
            reading = mapper.map_frequency(freq, sa)
            assert reading.swara == sym
            assert reading.saptak == 0
            assert reading.display_symbol == sym
            assert reading.f0_hz == freq  # never quantized
            assert abs(reading.deviation_cents) < 1e-6


def test_saptak_wrap_boundary_near_taar_sa() -> None:
    sa = 200.0
    mapper = SwaraMapper(tuning="equal")

    # 1190 cents above Sa is Taar Sa (-10 cents), NOT Madhya Sa!
    near_taar_sa = sa * (2.0 ** (1190.0 / 1200.0))
    r1 = mapper.map_frequency(near_taar_sa, sa)
    assert r1.swara == "S"
    assert r1.saptak == 1
    assert r1.saptak_name == "Taar"
    assert r1.display_symbol == "S'"
    assert abs(r1.deviation_cents - (-10.0)) < 1e-4

    # Mandra Pa (3/4 * Sa = 1/2 * 3/2 -> ~498.04 cents below Sa)
    mandra_pa = sa * (3.0 / 4.0)
    r2 = mapper.map_frequency(mandra_pa, sa)
    assert r2.swara == "P"
    assert r2.saptak == -1
    assert r2.saptak_name == "Mandra"
    assert r2.display_symbol == ".P"

    # Mandra Ma (2/3 * Sa = 1/2 * 4/3 -> ~701.96 cents below Sa)
    mandra_ma = sa * (2.0 / 3.0)
    r3 = mapper.map_frequency(mandra_ma, sa)
    assert r3.swara == "m"
    assert r3.saptak == -1
    assert r3.display_symbol == ".m"


def test_continuous_microtonal_deviation_preserved() -> None:
    sa = 240.0
    mapper = SwaraMapper(tuning="just")
    # Shuddha Ga (5/4 = 386.31c) sung 18.5 cents sharp (e.g. andolan peak)
    f0 = sa * (2.0 ** ((386.31 + 18.5) / 1200.0))
    r = mapper.map_frequency(f0, sa)
    assert r.swara == "G"
    assert r.f0_hz == f0
    assert math.isclose(r.deviation_cents, 18.5, abs_tol=0.05)


def test_parse_tonic_spec_and_western_labels() -> None:
    assert math.isclose(parse_tonic_spec("240"), 240.0)
    assert math.isclose(parse_tonic_spec("146.83"), 146.83)
    assert math.isclose(parse_tonic_spec("A4"), 440.0, abs_tol=1e-4)
    assert math.isclose(parse_tonic_spec("C#3"), 138.5913, abs_tol=0.01)
    assert math.isclose(parse_tonic_spec("Bb3"), 233.0819, abs_tol=0.01)

    note, off = hz_to_western_note(440.0)
    assert note == "A4" and abs(off) < 1e-4

    with pytest.raises(ValueError):
        parse_tonic_spec("not-a-note")
    with pytest.raises(ValueError):
        parse_tonic_spec("5")  # out of valid vocal range
