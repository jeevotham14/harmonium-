"""Phase 9 unit & multi-recording integration tests for Mukhda recognition & re-entry flow.

NOTE: Vocal WAV fixtures below are *synthesized* harmonic vocal tones routed through the
real Phases 1-9 DSP pipeline (FFT-YIN -> One-Euro trajectory -> phrase detector ->
mukhda recognizer -> re-entry predictor -> tihai scheduler -> harmonium synth).
Real human vocal recordings should also be tested via `--learn-mukhda-wav` and live mic.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from accompaniment.phrase_detector import VocalPhraseDetector
from accompaniment.state_controller import PerformanceStateController
from audio.replay import analyze_vocal_file
from config.settings import load_config
from harmonium.synth import HarmoniumEngine
from mukhda.coordinator import PerformanceCoordinator
from mukhda.profile import (
    MukhdaProfile,
    analyze_mukhda_structure,
    learn_mukhda_from_wav,
    load_mukhda,
    save_mukhda,
)
from mukhda.recognizer import MukhdaRecognizer
from mukhda.reentry import ReentryPredictor
from mukhda.renderer import render_full_flow_wav
from pitch.trajectory import TrajectoryPoint
from raga.raga_definition import symbol_to_hz
from rhythm.taal_tracker import TaalState


class _DummyEngine:
    """Tracks exact note_on/note_off/all_notes_off calls to verify zero overlap."""

    def __init__(self) -> None:
        self.active_keys: set[int] = set()
        self.events: list[tuple[str, int | None]] = []

    def note_on(self, key_id: int, velocity: float = 0.8, freq_hz_override: float | None = None) -> None:
        self.active_keys.add(key_id)
        self.events.append(("on", key_id))

    def note_off(self, key_id: int) -> None:
        self.active_keys.discard(key_id)
        self.events.append(("off", key_id))

    def all_notes_off(self) -> None:
        self.active_keys.clear()
        self.events.append(("all_off", None))


def _synth_vocal_phrase_wav(
    path: Path,
    symbols: list[str],
    note_durs_s: list[float],
    sa_hz: float = 196.04,
    sr: int = 44100,
    cents_offsets: list[float] | None = None,
    lead_silence_s: float = 0.15,
    tail_silence_s: float = 1.9,
    tuning: str = "just",
) -> Path:
    parts: list[np.ndarray] = [np.zeros(int(lead_silence_s * sr), dtype=np.float32)]
    for idx, (sym, dur_s) in enumerate(zip(symbols, note_durs_s)):
        hz = symbol_to_hz(sym, sa_hz, tuning=tuning)
        if cents_offsets and idx < len(cents_offsets):
            hz *= 2.0 ** (cents_offsets[idx] / 1200.0)
        n = int(round(dur_s * sr))
        t = np.arange(n, dtype=np.float64) / float(sr)
        # Subtle natural vibrato (4 cents)
        vib = 2.0 ** ((4.0 * np.sin(2.0 * np.pi * 5.0 * t)) / 1200.0)
        phase = 2.0 * np.pi * np.cumsum(hz * vib) / float(sr)
        sig = (
            0.50 * np.sin(phase)
            + 0.25 * np.sin(2.0 * phase + 0.2)
            + 0.12 * np.sin(3.0 * phase + 0.6)
            + 0.05 * np.sin(4.0 * phase)
        )
        atk = min(n // 5, int(0.025 * sr))
        rel = min(n // 4, int(0.045 * sr))
        env = np.ones(n, dtype=np.float64)
        if atk > 1:
            env[:atk] = np.linspace(0.0, 1.0, atk)
        if rel > 1:
            env[-rel:] = np.linspace(1.0, 0.0, rel)
        parts.append((0.35 * sig * env).astype(np.float32))
    parts.append(np.zeros(int(tail_silence_s * sr), dtype=np.float32))
    sf.write(str(path), np.concatenate(parts), sr)
    return path


def _make_pt(
    t: float,
    sym: str | None,
    voiced: bool,
    sa_hz: float = 196.04,
) -> TrajectoryPoint:
    if voiced and sym is not None:
        hz = symbol_to_hz(sym, sa_hz, tuning="just")
        cents = 1200.0 * math.log2(hz / sa_hz)
        return TrajectoryPoint(
            timestamp_s=t,
            voiced=True,
            confidence=0.95,
            raw_f0_hz=hz,
            smoothed_f0_hz=hz,
            sa_hz=sa_hz,
            raw_cents_from_sa=cents,
            smoothed_cents_from_sa=cents,
            velocity_cents_per_s=0.0,
            swara=None,
            display_symbol=sym,
            deviation_cents=0.0,
        )
    return TrajectoryPoint(
        timestamp_s=t,
        voiced=False,
        confidence=0.0,
        raw_f0_hz=0.0,
        smoothed_f0_hz=0.0,
        sa_hz=sa_hz,
        raw_cents_from_sa=None,
        smoothed_cents_from_sa=None,
        velocity_cents_per_s=0.0,
        swara=None,
        display_symbol=None,
        deviation_cents=None,
    )


def _locked_taal(matra: int, bpm: float = 110.0, phase: float = 0.0, sam_conf: float = 0.85) -> TaalState:
    beat_s = 60.0 / bpm
    matra_idx = (matra - 1) % 16
    matras_until_sam = (16 - matra_idx) % 16
    time_to_sam = ((16 - matra_idx) - phase) * beat_s
    return TaalState(
        taal_name="Teentaal",
        num_matras=16,
        locked=True,
        estimated_bpm=bpm,
        tempo_confidence=0.92,
        current_matra=matra,
        vibhag=(matra_idx // 4) + 1,
        beat_phase=phase,
        marker="SAM" if matra == 1 else ("KHALI" if matra == 9 else ("TALI" if matra in (5, 13) else "")),
        expected_bol="Dha",
        sam_confidence=sam_conf,
        matras_until_sam=matras_until_sam,
        time_to_next_sam_s=round(time_to_sam, 3),
        cycle_count=1,
        stroke_count=32,
    )


def test_manual_mukhda_analysis_and_json_roundtrip(tmp_path: Path) -> None:
    prof = MukhdaProfile.from_notation(
        ".N R G R S",
        raga_key="yaman",
        taal_key="teentaal",
        bpm=120.0,
        note_durations_beats=[1.0, 1.0, 1.0, 1.0, 1.5],
        sam_index=4,
        name="yaman_bandish",
        sa_hz=196.04,
    )
    assert prof.swara_sequence == (".N", "R", "G", "R", "S")
    assert prof.sam_swara == "S"
    assert prof.pickup_matras == pytest.approx(4.0, abs=1e-3)

    struct = analyze_mukhda_structure(prof, taal_key="teentaal")
    assert struct.note_count == 5
    assert struct.expected_start_matra == 13  # 4-beat pickup into Sam (13, 14, 15, 16 -> 1)
    assert struct.melodic_range_cents > 450.0
    assert struct.contour_direction == "arch"

    json_path = tmp_path / "mukhda.json"
    save_mukhda(prof, json_path)
    loaded = load_mukhda(json_path)
    assert loaded.swara_sequence == prof.swara_sequence
    assert loaded.pickup_matras == pytest.approx(prof.pickup_matras, abs=1e-3)
    assert loaded.raga_key == "yaman"


def test_multi_recording_learn_recognize_variations_and_reject_distractor(tmp_path: Path) -> None:
    """Test learning from WAV #1 and matching across 4 variations + rejecting distractor WAV."""
    cfg = load_config()
    cfg.music.tonic_hz = 196.04
    cfg.raga.name = "yaman"

    # Recording 1: Reference Yaman mukhda
    wav_ref = _synth_vocal_phrase_wav(
        tmp_path / "rec1_ref.wav",
        [".N", "R", "G", "R", "S"],
        [0.42, 0.42, 0.50, 0.42, 0.65],
    )
    # Recording 2: Exact repeat (slight timing jitter)
    wav_exact = _synth_vocal_phrase_wav(
        tmp_path / "rec2_repeat.wav",
        [".N", "R", "G", "R", "S"],
        [0.40, 0.44, 0.48, 0.40, 0.62],
    )
    # Recording 3: Faster tempo (~22% quicker) + slight pitch drift (±25 cents)
    wav_drift = _synth_vocal_phrase_wav(
        tmp_path / "rec3_fast_drift.wav",
        [".N", "R", "G", "R", "S"],
        [0.32, 0.34, 0.38, 0.32, 0.52],
        cents_offsets=[+20.0, -22.0, +18.0, -15.0, +5.0],
    )
    # Recording 4: Ornamental variation (extra fleeting kan-like 'M' between G and R)
    wav_orn = _synth_vocal_phrase_wav(
        tmp_path / "rec4_ornamented.wav",
        [".N", "R", "G", "M", "G", "R", "S"],
        [0.40, 0.42, 0.46, 0.14, 0.28, 0.40, 0.60],
    )
    # Recording 5: Unrelated distractor phrase (upper octave descending Bhairav-like / different motif)
    wav_dist = _synth_vocal_phrase_wav(
        tmp_path / "rec5_distractor.wav",
        ["P", "D", "N", "S'", "N", "D", "P"],
        [0.40, 0.40, 0.40, 0.50, 0.40, 0.40, 0.55],
    )

    profile = learn_mukhda_from_wav(wav_ref, cfg, bpm=120.0)
    assert profile.source == "learned_wav"
    assert ".N" in profile.swara_sequence and "S" in profile.swara_sequence

    rec = MukhdaRecognizer(profile=profile, match_threshold=0.68, tuning=cfg.music.tuning)

    for label, wav_path in [
        ("repeat", wav_exact),
        ("fast+drift", wav_drift),
        ("ornamented", wav_orn),
    ]:
        res = analyze_vocal_file(wav_path, cfg)
        assert res.phrases, f"Expected a completed phrase in {label}"
        ph = max(res.phrases, key=lambda p: len(p.swara_sequence))
        m = rec.match_phrase(ph, trajectory_points=res.points, allow_adapt=True)
        assert m.matched, f"Failed to recognize {label}: {m}"
        assert m.confidence >= 0.68

    # Distractor must NOT match
    res_dist = analyze_vocal_file(wav_dist, cfg)
    assert res_dist.phrases
    ph_dist = max(res_dist.phrases, key=lambda p: len(p.swara_sequence))
    m_dist = rec.match_phrase(ph_dist, trajectory_points=res_dist.points, allow_adapt=False)
    assert not m_dist.matched, f"Distractor falsely matched mukhda: {m_dist}"
    # Template adapted slightly from high-confidence matches
    assert profile.learning_count >= 2


def test_multi_raga_mukhda_profiles(tmp_path: Path) -> None:
    """Verify mukhda learning & recognition works for Bhairav and Bhupali too."""
    cfg = load_config()
    cfg.music.tonic_hz = 196.04

    for raga_key, notes in [
        ("bhairav", ["G", "m", "r", "S"]),
        ("bhupali", ["P", "G", "R", "S"]),
    ]:
        cfg.raga.name = raga_key
        wav = _synth_vocal_phrase_wav(
            tmp_path / f"{raga_key}.wav",
            notes,
            [0.42, 0.42, 0.42, 0.65],
        )
        prof = learn_mukhda_from_wav(wav, cfg, raga_key=raga_key, bpm=110.0)
        rec = MukhdaRecognizer(profile=prof, tuning=cfg.music.tuning)
        m = rec.match_sequence(notes, duration_s=prof.duration_s, allow_adapt=False)
        assert m.matched, f"Expected {raga_key} mukhda match, got {m}"


def test_reentry_predictor_taal_pickup_and_pause_history() -> None:
    prof = MukhdaProfile.from_notation(
        ".N R G R S",
        raga_key="yaman",
        taal_key="teentaal",
        bpm=120.0,
        note_durations_beats=[1.0, 1.0, 1.0, 1.0, 1.0],
        sam_index=4,  # 4-beat pickup before Sam -> matra 13
    )
    pred = ReentryPredictor()

    # At matra 6 of Teentaal (120 BPM, 0.5s/beat), Sam is 11 beats away (5.5s),
    # pickup (4 beats before Sam) is expected at matra 13 (3.5s from now).
    ts = _locked_taal(matra=6, bpm=120.0, phase=0.0, sam_conf=0.90)
    r = pred.predict(now_s=10.0, pause_elapsed_s=1.0, mukhda=prof, taal_state=ts)
    assert r.strategy == "taal_pickup_locked"
    assert r.expected_reentry_matra == 13
    assert r.expected_sam_in_s == pytest.approx(5.5, abs=0.05)
    assert r.expected_reentry_in_s == pytest.approx(3.5, abs=0.05)
    assert not r.should_yield_now

    # At matra 9 (8 beats to Sam), should signal tihai start!
    ts9 = _locked_taal(matra=9, bpm=120.0, phase=0.0, sam_conf=0.90)
    r9 = pred.predict(now_s=11.5, pause_elapsed_s=2.5, mukhda=prof, taal_state=ts9, preferred_tihai_beats=8.0)
    assert r9.should_start_tihai

    # Immediate hard yield when vocalist starts singing
    rv = pred.predict(now_s=12.0, pause_elapsed_s=3.0, singer_voiced=True, mukhda=prof, taal_state=ts9)
    assert rv.should_yield_now
    assert rv.strategy == "vocal_onset"

    # Without taal lock, adapts to observed pause history
    pred.record_observed_pause(4.0)
    pred.record_observed_pause(4.2)
    rp = pred.predict(now_s=20.0, pause_elapsed_s=2.0, mukhda=prof, taal_state=None)
    assert rp.strategy == "pause_history"
    assert rp.expected_reentry_in_s == pytest.approx(2.0, abs=0.3)


def test_complete_performance_flow_and_no_overlap_on_reentry() -> None:
    """Walk full cycle: Mukhda -> Pause -> Improv -> Tihai -> Sam -> Singer resumes mukhda."""
    prof = MukhdaProfile.from_notation(".N R G R S", raga_key="yaman", taal_key="teentaal", bpm=120.0)
    coord = PerformanceCoordinator(
        raga_key="yaman",
        taal_key="teentaal",
        mukhda=prof,
        fallback_bpm=120.0,
        seed=7,
    )
    perf_ctrl = PerformanceStateController(VocalPhraseDetector(hop_seconds=0.02))
    engine = _DummyEngine()

    dt = 0.02
    t = 0.0
    stages_seen: list[str] = []

    def _step(sym: str | None, voiced: bool, matra: int) -> None:
        nonlocal t
        pt = _make_pt(t, sym, voiced)
        psnap, _ = perf_ctrl.update(pt)
        beat_phase = ((t % 0.5) / 0.5)
        ts = _locked_taal(matra=matra, bpm=120.0, phase=beat_phase, sam_conf=0.90)
        snap, _ = coord.update(t, pt, perf_snap=psnap, taal_state=ts, sa_hz=196.04, engine=engine)
        if not stages_seen or stages_seen[-1] != snap.stage:
            stages_seen.append(snap.stage)
        t += dt

    # 1. Singer sings mukhda (.N R G R S) over ~2.0s (matras 1..4)
    for sym in [".N", "R", "G", "R", "S"]:
        for _ in range(20):
            m = (int(t / 0.5) % 16) + 1
            _step(sym, True, m)

    assert "MUKHDA_DETECTED" in stages_seen

    # 2. Singer pauses from matra 5 through matra 16 (6.0s pause -> handoff -> improv -> tihai -> Sam!)
    # 120 BPM => 0.5s/beat. At t=2.0 -> matra 5. Next Sam (matra 1) is at t=8.0 (6.0s later).
    while t < 8.1:
        m = (int(t / 0.5) % 16) + 1
        _step(None, False, m)

    assert "VOCAL_PAUSE" in stages_seen
    assert "AI_IMPROVISING" in stages_seen or "AI_TIHAI" in stages_seen
    assert "AI_TIHAI" in stages_seen
    assert "SAM_LANDING" in stages_seen

    # 3. Singer resumes mukhda right after Sam!
    for sym in [".N", "R", "G", "R", "S"]:
        for _ in range(20):
            m = (int(t / 0.5) % 16) + 1
            _step(sym, True, m)

    assert "SINGER_MUKHDA_RESUME" in stages_seen
    # AI must have turned off every active key immediately when singer resumed
    assert len(engine.active_keys) == 0
    assert coord._cycles_completed >= 1


def test_early_reentry_mid_tihai_cancels_immediately() -> None:
    """If the vocalist jumps in early mid-tihai, AI stops immediately without playing over them."""
    prof = MukhdaProfile.from_notation(".N R G R S", raga_key="yaman", taal_key="teentaal", bpm=120.0)
    coord = PerformanceCoordinator(raga_key="yaman", taal_key="teentaal", mukhda=prof, fallback_bpm=120.0, seed=1)
    perf_ctrl = PerformanceStateController(VocalPhraseDetector(hop_seconds=0.02))
    engine = _DummyEngine()

    t = 0.0
    dt = 0.02

    def _tick(sym: str | None, voiced: bool, matra: int):
        nonlocal t
        pt = _make_pt(t, sym, voiced)
        psnap, _ = perf_ctrl.update(pt)
        ts = _locked_taal(matra=matra, bpm=120.0, phase=0.0, sam_conf=0.90)
        snap, evs = coord.update(t, pt, perf_snap=psnap, taal_state=ts, sa_hz=196.04, engine=engine)
        t += dt
        return snap, evs

    # Initial phrase ending on Sa
    for _ in range(40):
        _tick("S", True, 7)

    # Pause until AI enters tihai on matra 9
    for _ in range(80):
        snap, _ = _tick(None, False, 9)
        if snap.stage == "AI_TIHAI":
            break
    assert coord.stage == "AI_TIHAI"
    assert coord.tihai_scheduler.state.status in ("SCHEDULED", "PLAYING")

    # Singer interrupts early! After reentry_confirm_s (~0.04s), AI MUST cancel & silence all notes.
    yield_seen = False
    for _ in range(6):
        snap, evs = _tick("G", True, 11)
        if any(e.kind == "yield_to_singer" for e in evs):
            yield_seen = True

    assert yield_seen
    assert coord.tihai_scheduler.state.status == "CANCELLED"
    assert len(engine.active_keys) == 0
    assert coord.stage == "SINGER_MUKHDA_RESUME"
    assert snap.last_overlap_ms <= 60.0  # bounded strictly by reentry confirmation window


def test_render_full_flow_wav_demo(tmp_path: Path) -> None:
    prof = MukhdaProfile.from_notation(".N R G R S", raga_key="yaman", taal_key="teentaal", bpm=110.0)
    eng = HarmoniumEngine(sample_rate=44100, register="coupled_bm", volume=0.55)
    out = tmp_path / "full_flow.wav"
    report = render_full_flow_wav(out, prof, eng, bpm=110.0, sa_hz=196.04, sample_rate=44100, with_taal_clicks=True)
    assert out.exists() and out.stat().st_size > 10000
    assert report.tihai_plan.validation.valid
    assert report.resumed_mukhda_time_s == pytest.approx(report.sam_time_s, abs=1e-3)
    data, sr = sf.read(str(out))
    assert sr == 44100
    assert np.isfinite(data).all()
    assert float(np.max(np.abs(data))) > 0.05
