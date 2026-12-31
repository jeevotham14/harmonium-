"""Tests for Phase 7 real-time tabla stroke detection and adaptive Teentaal tracking.

NOTE: Synthesized tabla fixtures emulate bayan (bass pitch-drop 95-160 Hz) and dayan
(tuned treble 340-660 Hz) strokes for deterministic testing. They are NOT recordings of
a human tabla player; use `python main.py --tabla-wav <file>` to validate real performances.
"""

from __future__ import annotations

import math
import time

import numpy as np

from rhythm.stroke_detector import TablaStrokeDetector
from rhythm.taal import get_taal
from rhythm.taal_tracker import TaalTracker


def _synth_bayan(sr: int, dur: float = 0.22, amp: float = 0.65) -> np.ndarray:
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / float(sr)
    freq = 155.0 - 52.0 * np.minimum(1.0, t / 0.06)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    return (amp * np.exp(-t * 14.0) * np.sin(phase)).astype(np.float32)


def _synth_dayan(sr: int, dur: float = 0.14, freq: float = 392.0, amp: float = 0.55) -> np.ndarray:
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.65 * np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * 1.98 * freq * t)
    rng = np.random.default_rng(7)
    attack_click = np.exp(-t * 220.0) * rng.standard_normal(n) * 0.25
    return (amp * np.exp(-t * 26.0) * sig + attack_click).astype(np.float32)


def _synth_teentaal_audio(
    sr: int,
    num_cycles: int,
    bpm_start: float,
    bpm_end: float | None = None,
    jitter_s: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, list[tuple[float, int]]]:
    """Generate Teentaal theka audio; returns `(audio, [(hit_time_s, matra_1to16), ...])`."""
    taal = get_taal("teentaal")
    rng = np.random.default_rng(seed)
    bpm_end = bpm_start if bpm_end is None else bpm_end

    total_beats = num_cycles * 16
    hit_times: list[tuple[float, int]] = []
    cursor = 0.15
    for b in range(total_beats):
        frac = b / max(total_beats - 1, 1)
        bpm = bpm_start + (bpm_end - bpm_start) * frac
        jit = float(rng.uniform(-jitter_s, jitter_s)) if jitter_s > 0.0 else 0.0
        hit_t = max(0.05, cursor + jit)
        hit_times.append((hit_t, (b % 16) + 1))
        cursor += 60.0 / bpm

    total_len = int((cursor + 0.6) * sr)
    audio = np.zeros(total_len, dtype=np.float32)
    bayan = _synth_bayan(sr)
    dayan = _synth_dayan(sr)

    for hit_t, matra in hit_times:
        pos = int(hit_t * sr)
        has_bass = taal.bayan_pattern[matra - 1] > 0.5
        sam_boost = 1.25 if matra == 1 else (1.08 if matra in (5, 13) else 1.0)
        if has_bass:
            e_b = min(total_len, pos + bayan.size)
            audio[pos:e_b] += bayan[: e_b - pos] * sam_boost
            e_d = min(total_len, pos + dayan.size)
            audio[pos:e_d] += dayan[: e_d - pos] * 0.85
        else:
            e_d = min(total_len, pos + dayan.size)
            audio[pos:e_d] += dayan[: e_d - pos] * 0.95

    peak = float(np.max(np.abs(audio)))
    if peak > 0.95:
        audio = audio / peak * 0.90
    return audio, hit_times


def _run_tracker(audio: np.ndarray, sr: int = 44100, block: int = 256):
    det = TablaStrokeDetector(sample_rate=sr)
    trk = TaalTracker(taal="teentaal")
    strokes = []
    for start in range(0, audio.size, block):
        for st in det.push_samples(audio[start : start + block]):
            strokes.append(st)
            trk.on_stroke(st)
    for st in det.flush():
        strokes.append(st)
        trk.on_stroke(st)
    return strokes, trk


def test_teentaal_definition_structure() -> None:
    t = get_taal("teentaal")
    assert t.num_matras == 16
    assert sum(t.vibhags) == 16
    assert t.marker_for_matra(1) == "SAM"
    assert t.marker_for_matra(5) == "TALI"
    assert t.marker_for_matra(9) == "KHALI"
    assert t.marker_for_matra(13) == "TALI"
    assert len(t.theka_bols) == 16 and len(t.bayan_pattern) == 16


def test_stroke_classification_separates_bayan_and_dry_khali() -> None:
    sr = 44100
    audio, hits = _synth_teentaal_audio(sr, num_cycles=1, bpm_start=100.0)
    strokes, _ = _run_tracker(audio, sr=sr)
    assert len(strokes) >= 14

    bass_hits = [s for s in strokes if s.kind in ("bass_open", "accent")]
    dry_hits = [s for s in strokes if s.kind == "treble_dry"]
    # Teentaal has 12 bayan strokes (1-9, 14-16) and 4 dry khali strokes (10-13)
    assert len(bass_hits) >= 9
    assert len(dry_hits) >= 3
    assert np.mean([s.bass_ratio for s in bass_hits]) > np.mean([s.bass_ratio for s in dry_hits]) + 0.20


def test_steady_teentaal_tracks_bpm_and_sam_without_manual_bpm() -> None:
    sr = 44100
    target_bpm = 100.0
    audio, hits = _synth_teentaal_audio(sr, num_cycles=3, bpm_start=target_bpm)
    strokes, trk = _run_tracker(audio, sr=sr)
    # Check state right after final stroke (matra 16 of cycle 3 -> next is Sam!)
    st = trk.current
    assert st.locked is True
    assert st.estimated_bpm is not None
    assert abs(st.estimated_bpm - target_bpm) <= 3.5
    assert st.sam_confidence >= 0.45
    # Verify detected matra at end of 3 complete 16-beat cycles is within ±1 beat of matra 16
    assert st.current_matra in (15, 16, 1), f"Expected near matra 16, got {st.current_matra}"


def test_human_timing_jitter_teentaal_stays_locked() -> None:
    sr = 44100
    target_bpm = 120.0
    audio, _ = _synth_teentaal_audio(sr, num_cycles=3, bpm_start=target_bpm, jitter_s=0.018, seed=9)
    _, trk = _run_tracker(audio, sr=sr)
    st = trk.current
    assert st.locked is True
    assert st.estimated_bpm is not None
    assert abs(st.estimated_bpm - target_bpm) <= 5.0
    grid = trk.format_matra_grid()
    assert "X" in grid and "0" in grid and "|" in grid


def test_tempo_acceleration_adapts_dynamically() -> None:
    sr = 44100
    audio, _ = _synth_teentaal_audio(sr, num_cycles=4, bpm_start=92.0, bpm_end=128.0)
    det = TablaStrokeDetector(sample_rate=sr)
    trk = TaalTracker(taal="teentaal")
    bpm_early = None
    bpm_late = None
    count = 0
    for start in range(0, audio.size, 256):
        for st in det.push_samples(audio[start : start + 256]):
            state = trk.on_stroke(st)
            count += 1
            if count == 12 and state.estimated_bpm is not None:
                bpm_early = state.estimated_bpm
            if state.estimated_bpm is not None:
                bpm_late = state.estimated_bpm
    assert bpm_early is not None and bpm_late is not None
    assert bpm_late > bpm_early + 18.0, f"Expected acceleration: early={bpm_early}, late={bpm_late}"


def test_silence_produces_no_strokes_and_real_time_budget() -> None:
    sr = 44100
    det = TablaStrokeDetector(sample_rate=sr)
    sil = np.zeros(sr, dtype=np.float32)
    t0 = time.perf_counter()
    strokes = det.push_samples(sil)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert strokes == []
    # Processing 1 full second of tabla audio must be tiny fraction of 1000 ms
    assert dt_ms < 150.0
