"""Validation tests for Phase 6 raga grammar, rule validator, and controlled improviser."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from accompaniment.phrase_detector import VocalPhrase
from harmonium.synth import HarmoniumEngine
from raga.improviser import RagaImproviser
from raga.player import render_improvised_phrase, render_raga_demo_wav
from raga.raga_definition import RAGAS, get_raga, strip_saptak, symbol_to_hz
from raga.validator import RagaValidator


def _dummy_vocal_phrase(end_swara: str) -> VocalPhrase:
    return VocalPhrase(
        phrase_id=1,
        start_s=0.0,
        end_s=2.0,
        duration_s=2.0,
        swara_sequence=("S", "R", end_swara),
        start_swara="S",
        end_swara=end_swara,
        min_cents=0.0,
        max_cents=702.0,
        swara_dwell_ms={end_swara: 300.0},
        end_cents_from_sa=0.0,
        end_deviation_cents=0.0,
        end_velocity_cents_per_s=15.0,
        ended_on_nyasa=(strip_saptak(end_swara) in {"S", "P", "m", "M"}),
        ornaments=(),
        pause_kind_after="handoff",
        handoff_confidence=0.88,
    )


def test_all_raga_definitions_are_internally_consistent() -> None:
    for key, raga in RAGAS.items():
        assert raga.allowed_swaras.isdisjoint(raga.varjit_swaras), key
        assert raga.vadi in raga.allowed_swaras, key
        assert raga.samvadi in raga.allowed_swaras, key
        assert raga.nyasa_swaras.issubset(raga.allowed_swaras), key
        val = RagaValidator(raga)
        for name, seq in (
            ("aroha", raga.aroha),
            ("avaroha", raga.avaroha),
            ("pakad", raga.pakad),
        ):
            res = val.validate_phrase(seq, require_nyasa_end=False)
            assert res.valid, f"{key} {name} violations: {res.violations}"
        for motif in raga.characteristic_phrases:
            res = val.validate_phrase(motif, require_nyasa_end=False)
            assert res.valid, f"{key} prayoga {motif} violations: {res.violations}"


def test_validator_rejects_varjit_swaras_and_forbidden_bigrams() -> None:
    yaman = get_raga("yaman")
    val = RagaValidator(yaman)

    # Shuddha Ma ('m') is strictly varjit in Yaman!
    bad_varjit = val.validate_phrase(("S", "R", "G", "m", "P"))
    assert bad_varjit.valid is False
    assert any("varjit_swara" in v for v in bad_varjit.violations)

    # Direct abrupt Sa -> Pa jump is forbidden in Yaman responses
    bad_leap = val.validate_phrase(("S", "P", "M", "G", "R", "S"))
    assert bad_leap.valid is False
    assert any("forbidden_bigram" in v for v in bad_leap.violations)

    # Classic Yaman pakad passes cleanly
    good = val.validate_phrase(yaman.pakad)
    assert good.valid is True
    assert good.adherence_score >= 0.95


@pytest.mark.parametrize("raga_name,count", [("yaman", 100), ("bhairav", 30), ("bhupali", 30)])
def test_100_percent_of_generated_responses_pass_raga_rules(raga_name: str, count: int) -> None:
    raga = get_raga(raga_name)
    imp = RagaImproviser(raga=raga, tuning="just", max_notes=8, min_notes=3, seed=123)
    end_swaras = list(raga.nyasa_swaras)

    previous_syms = None
    repeats = 0
    for i in range(count):
        prev = _dummy_vocal_phrase(end_swaras[i % len(end_swaras)])
        ph = imp.generate_response(preceding_phrase=prev, window_s=3.0, sa_hz=196.04)
        assert ph.validation.valid, f"{raga_name} #{i}: {ph.symbols} -> {ph.validation.violations}"
        assert ph.total_duration_s <= 3.6
        # Verify no varjit swara appears anywhere (including kan grace hints!)
        for ev in ph.events:
            assert strip_saptak(ev.symbol) in raga.allowed_swaras
            if ev.kan_symbol is not None:
                assert strip_saptak(ev.kan_symbol) in raga.allowed_swaras
        if ph.symbols == previous_syms:
            repeats += 1
        previous_syms = ph.symbols

    assert repeats < count * 0.25, f"Too many consecutive identical motifs: {repeats}/{count}"


def test_render_yaman_response_wav_has_valid_audio_and_no_clipping(tmp_path: Path) -> None:
    imp = RagaImproviser("yaman", tuning="just", seed=7)
    phrases = [
        imp.generate_response(_dummy_vocal_phrase(s), window_s=2.8, sa_hz=196.04)
        for s in ("S", "G", "P", "R")
    ]
    eng = HarmoniumEngine(sample_rate=44100, register="coupled_bm", volume=0.70)
    out = render_raga_demo_wav(tmp_path / "yaman.wav", phrases, eng, sa_hz=196.04)
    assert out.exists() and out.stat().st_size > 150_000

    # Verify individual phrase renders cleanly with zero NaN or clipping
    sig = render_improvised_phrase(phrases[0], eng, sa_hz=196.04) if False else render_improvised_phrase(phrases[0], eng, drone_sa_hz=196.04)
    assert np.all(np.isfinite(sig))
    assert float(np.max(np.abs(sig))) <= 0.98
    assert float(np.sqrt(np.mean(sig ** 2))) > 0.02
    # Confirm Just Intonation pitch mapping for Yaman tivra Ma (45/32 * 196.04)
    assert abs(symbol_to_hz("M", 196.04, tuning="just") - 196.04 * 45.0 / 32.0) < 0.01
