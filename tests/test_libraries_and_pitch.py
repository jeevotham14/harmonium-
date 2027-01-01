"""Validation tests for Part A (no G3 lock / full pitch tracking), Part B (35+ ragas), Part C (15+ taals)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from config.settings import load_config
from pitch.pipeline import VocalPitchPipeline
from pitch.trajectory import PitchTrajectoryBuffer
from raga.catalog import ALL_SWARAS, THAATS
from raga.improviser import RagaImproviser
from raga.raga_definition import (
    RAGAS,
    RagaDefinition,
    get_raga,
    load_custom_ragas,
    save_custom_raga,
    search_ragas,
    strip_saptak,
)
from rhythm.stroke_detector import TablaStroke
from rhythm.taal import (
    TAALS,
    TaalDefinition,
    get_taal,
    load_custom_taals,
    save_custom_taal,
    search_taals,
)
from rhythm.taal_tracker import TaalTracker
from tihai.generator import TihaiGenerator


def _tone(hz: float, dur_s: float, sr: int = 44100, amp: float = 0.35) -> np.ndarray:
    t = np.arange(int(dur_s * sr), dtype=np.float64) / sr
    return (amp * (0.55 * np.sin(2 * np.pi * hz * t) + 0.25 * np.sin(4 * np.pi * hz * t) + 0.1 * np.sin(6 * np.pi * hz * t))).astype(np.float32)


def test_part_a_no_g3_lock_all_registers_chromatic_taan_and_silence() -> None:
    cfg = load_config()
    sr = cfg.audio.sample_rate
    pipe = VocalPitchPipeline(sr, cfg.pitch)
    traj = PitchTrajectoryBuffer(hop_seconds=cfg.pitch.hop_size / sr)

    # Low, middle, high + chromatic + off-grid microtonal pitches (never stuck on G3!)
    targets = [
        82.41, 110.00, 130.81, 138.59, 146.83, 155.56, 164.81, 174.61,
        185.00, 196.00, 207.65, 220.00, 233.08, 246.94, 261.63, 329.63,
        392.00, 523.25, 220.0 * 2 ** (27.0 / 1200.0), 293.66 * 2 ** (-34.0 / 1200.0),
    ]
    for f_true in targets:
        pipe.reset()
        ests = pipe.push_samples(_tone(f_true, 0.12, sr))
        voiced = [e for e in ests if e.voiced]
        assert voiced, f"Failed to voice {f_true:.2f} Hz"
        med_hz = float(np.median([e.f0_hz for e in voiced]))
        err_c = abs(1200.0 * math.log2(med_hz / f_true))
        assert err_c < 2.0, f"{f_true:.2f} Hz off by {err_c:.2f}c (got {med_hz:.2f})"

    # Silence and pure white noise must NOT return G3 or any fake pitch
    pipe.reset()
    sil_ests = pipe.push_samples(np.zeros(4096, dtype=np.float32))
    assert sil_ests and all((not e.voiced and e.f0_hz == 0.0) for e in sil_ests)

    pipe.reset()
    noise = (0.2 * np.random.default_rng(1).standard_normal(4096)).astype(np.float32)
    n_ests = pipe.push_samples(noise)
    assert n_ests and all(not e.voiced for e in n_ests)

    # Fast ascending sargam taan tracks dynamically across full octave without locking
    sargam = [196.0, 220.0, 246.94, 277.18, 293.66, 329.63, 369.99, 392.0]
    taan_wav = np.concatenate([_tone(h, 0.09, sr) for h in sargam])
    pipe.reset()
    seen_hz = []
    for e in pipe.push_samples(taan_wav):
        pt = traj.push(e.f0_hz, e.confidence, e.voiced, sa_hz=None)
        if pt.voiced:
            seen_hz.append(pt.raw_f0_hz)
    assert min(seen_hz) < 205.0 and max(seen_hz) > 380.0
    assert max(seen_hz) - min(seen_hz) > 180.0


def test_part_b_comprehensive_raga_library_all_10_thaats_and_custom(tmp_path: Path) -> None:
    # All 10 Bhatkhande thaats must be present
    present_thaats = {r.thaat for r in RAGAS.values()}
    for th in THAATS:
        assert th in present_thaats, f"Missing thaat {th}"

    # Verify all requested core ragas + bhoopali alias
    expected = [
        "yaman", "bhupali", "bhoopali", "bhairav", "ahir_bhairav", "bhairavi",
        "malkauns", "darbari_kanada", "bageshri", "bhimpalasi", "kafi", "khamaj",
        "desh", "bihag", "hamsadhwani", "jog", "jaunpuri", "todi", "miyan_ki_todi",
        "multani", "marwa", "puriya", "puriya_dhanashree", "shree", "basant",
        "kedar", "hameer", "tilak_kamod", "jhinjhoti", "rageshree", "charukeshi",
        "shivranjani", "patdeep", "gaud_sarang", "vrindavani_sarang", "shuddha_kalyan",
    ]
    for name in expected:
        r = get_raga(name)
        assert r.aroha and r.avaroha and r.pakad and r.characteristic_phrases
        assert r.vadi and r.samvadi and r.time_of_day
        assert strip_saptak(r.vadi) in r.allowed_swaras
        assert strip_saptak(r.samvadi) in r.allowed_swaras

    # Confirm improvisation & tihai work cleanly for EVERY raga in the library!
    for key, r in RAGAS.items():
        imp = RagaImproviser(raga=key, seed=7)
        ph = imp.generate_response(window_s=2.8, sa_hz=220.0)
        assert ph.validation.valid, f"Improviser failed validation on {key}: {ph.validation}"
        gen = TihaiGenerator(raga=key, taal="teentaal")
        plan = gen.generate(start_matra=9, bpm=110.0, sa_hz=220.0)
        assert plan.span_matras == 8.0 and abs(plan.notes[-1].beat_offset - 8.0) < 1e-8

    # Search works
    assert any(r.key == "yaman" for r in search_ragas("yam", thaat="Kalyan"))

    # Custom raga save & reload
    custom_file = tmp_path / "custom_ragas.json"
    cr = RagaDefinition(
        key="audit_test_raga", name="Audit Test Raga", thaat="Kalyan", jati="Audav-Audav",
        time_of_day="Evening", vadi="G", samvadi="D",
        allowed_swaras=frozenset({"S", "R", "G", "P", "D"}),
        varjit_swaras=ALL_SWARAS - frozenset({"S", "R", "G", "P", "D"}),
        nyasa_swaras=frozenset({"S", "G", "P"}),
        aroha=("S", "R", "G", "P", "D", "S'"), avaroha=("S'", "D", "P", "G", "R", "S"),
        pakad=("G", "R", "S"), characteristic_phrases=(("S", "R", "G", "R", "S"),),
        forbidden_bigrams=frozenset(), kan_hints={},
    )
    save_custom_raga(cr, custom_file)
    RAGAS.pop("audit_test_raga", None)
    assert load_custom_ragas(custom_file) == 1
    assert get_raga("audit_test_raga").name == "Audit Test Raga"
    RAGAS.pop("audit_test_raga", None)


def test_part_c_comprehensive_taal_library_and_tracking(tmp_path: Path) -> None:
    expected_matras = {
        "teentaal": 16, "ektaal": 12, "jhaptal": 10, "rupak": 7, "dadra": 6,
        "keharwa": 8, "deepchandi": 14, "dhamar": 14, "chautaal": 12, "jhumra": 14,
        "tilwada": 16, "pancham_sawari": 15, "ada_chautaal": 14, "sooltaal": 10, "teevra": 7,
    }
    for key, n_m in expected_matras.items():
        t = get_taal(key)
        assert t.num_matras == n_m
        assert sum(t.vibhags) == n_m
        assert len(t.theka_bols) == n_m
        assert len(t.bayan_pattern) == n_m
        assert len(t.layakari) == 4
        assert "|" in t.format_structure()

    # Verify TaalTracker locks tempo & aligns Sam on non-Teentaal taals (Jhaptal, Dadra, Rupak)
    for key, bpm in [("jhaptal", 105.0), ("dadra", 115.0), ("rupak", 100.0)]:
        td = get_taal(key)
        trk = TaalTracker(taal=key)
        beat_s = 60.0 / bpm
        for i in range(td.num_matras * 3):
            b = td.bayan_pattern[i % td.num_matras]
            kind = "accent" if (i % td.num_matras == 0 and b > 0.5) else ("bass_open" if b > 0.5 else "treble_dry")
            trk.on_stroke(TablaStroke(timestamp_s=i * beat_s, strength=1.0, low_energy=b, high_energy=1.0 - b, bass_ratio=b, kind=kind))
        st = trk.current
        assert st.locked and abs((st.estimated_bpm or 0) - bpm) <= 2.0

        # Tihai also resolves exactly on Sam for every taal!
        plan = TihaiGenerator(raga="yaman", taal=key).generate(start_matra=max(1, td.num_matras - 4), bpm=bpm, sa_hz=220.0)
        assert abs(plan.notes[-1].beat_offset - plan.span_matras) < 1e-8

    assert any(t.key == "jhaptal" for t in search_taals("10"))

    # Custom taal save & reload
    ct_file = tmp_path / "custom_taals.json"
    ct = TaalDefinition(
        key="audit_test_taal", name="Audit 9", num_matras=9, vibhags=(2, 3, 2, 2),
        sam_matra=1, tali_matras=frozenset({1, 3, 8}), khali_matras=frozenset({6}),
        theka_bols=("Dha", "Na", "Dhi", "Dhi", "Na", "Ti", "Na", "Dha", "Na"),
        bayan_pattern=(1, 0, 1, 1, 0, 0, 0, 1, 0), default_bpm=108.0,
    )
    save_custom_taal(ct, ct_file)
    TAALS.pop("audit_test_taal", None)
    assert load_custom_taals(ct_file) == 1
    assert get_taal("audit_test_taal").num_matras == 9
    TAALS.pop("audit_test_taal", None)
