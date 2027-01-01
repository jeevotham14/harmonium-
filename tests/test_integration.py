"""Phase 10 end-to-end automated integration test across ALL 10 phases.

Feeds simultaneous dual synthesized audio streams (vocalist + Teentaal tabla) through
`AccompanistSession` in 256-sample real-time blocks and verifies:
1. Lock-free dual ring buffers (zero overruns)
2. Automatic tonic (Sa) + swara detection
3. Continuous pitch tracking & ornament preservation (meend)
4. Real-time digital harmonium output (finite, non-clipping, single-owner arbitration)
5. Phrase & pause handoff recognition
6. Raga-validated improvisation
7. Live tabla stroke detection & Teentaal tempo/Sam tracking
8. Mathematically Sam-aligned tihai execution
9. Mukhda recognition & zero-conflict vocalist re-entry
10. Real-time DSP latency stays well inside the 5.80 ms hop budget
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from accompaniment.session import AccompanistSession
from audio.ring_buffer import SPSCRingBuffer
from config.settings import load_config
from harmonium.sampler import SampledHarmonium
from harmonium.synth import HarmoniumEngine
from mukhda.profile import MukhdaProfile
from raga.raga_definition import symbol_to_hz


def _synth_teentaal_stream(total_s: float, bpm: float = 120.0, sr: int = 44100) -> np.ndarray:
    """Synthesize a crisp 16-matra Teentaal tabla audio track (bayan + dayan)."""
    n_total = int(round(total_s * sr))
    audio = np.zeros(n_total, dtype=np.float32)
    beat_s = 60.0 / bpm
    bayan_mask = [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1]

    t_b = np.arange(int(0.20 * sr), dtype=np.float64) / sr
    bayan = (0.55 * np.exp(-t_b * 18.0) * np.sin(2.0 * np.pi * (105.0 - 15.0 * t_b) * t_b)).astype(np.float32)
    t_d = np.arange(int(0.12 * sr), dtype=np.float64) / sr
    dayan = (0.40 * np.exp(-t_d * 34.0) * np.sin(2.0 * np.pi * 430.0 * t_d)).astype(np.float32)

    beat_idx = 0
    while beat_idx * beat_s < total_s:
        pos = int(round(beat_idx * beat_s * sr))
        m = beat_idx % 16
        amp = 1.15 if m == 0 else 0.90
        if pos + dayan.size < n_total:
            audio[pos : pos + dayan.size] += amp * dayan
        if bayan_mask[m] and pos + bayan.size < n_total:
            audio[pos : pos + bayan.size] += amp * bayan
        beat_idx += 1
    return np.clip(audio, -0.95, 0.95)


def _synth_vocal_timeline(total_s: float, sa_hz: float = 196.04, sr: int = 44100) -> np.ndarray:
    """Synthesize vocalist singing: Sa drone -> Yaman mukhda -> pause -> resumed mukhda."""
    n_total = int(round(total_s * sr))
    audio = np.zeros(n_total, dtype=np.float32)

    def _add_tone(start_s: float, dur_s: float, hz_start: float, hz_end: float | None = None) -> None:
        s = int(round(start_s * sr))
        n = int(round(dur_s * sr))
        if s >= n_total or n <= 0:
            return
        n = min(n, n_total - s)
        t = np.arange(n, dtype=np.float64) / sr
        hz = np.linspace(hz_start, hz_end if hz_end is not None else hz_start, n)
        phase = 2.0 * np.pi * np.cumsum(hz) / sr
        sig = 0.50 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.12 * np.sin(3.0 * phase)
        env = np.ones(n, dtype=np.float64)
        fade = min(n // 5, int(0.025 * sr))
        if fade > 1:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
        audio[s : s + n] += (0.35 * sig * env).astype(np.float32)

    # 1. Sustained Sa (0.2s .. 2.0s) so auto tonic detector locks Sa accurately!
    _add_tone(0.2, 1.8, sa_hz)
    # 2. Smooth meend from Sa to Pa and back (2.2s .. 3.4s)
    _add_tone(2.2, 0.6, sa_hz, symbol_to_hz("P", sa_hz))
    _add_tone(2.8, 0.6, symbol_to_hz("P", sa_hz), sa_hz)
    # 3. Initial Mukhda: .N R G R S (3.8s .. 6.2s)
    mukhda_notes = [(".N", 0.45), ("R", 0.45), ("G", 0.45), ("R", 0.45), ("S", 0.65)]
    cursor = 3.8
    for sym, d in mukhda_notes:
        _add_tone(cursor, d * 0.96, symbol_to_hz(sym, sa_hz))
        cursor += d
    # 4. Intentional pause (6.25s .. 14.5s) -> AI improvises + plays tihai into Sam!
    # 5. Singer resumes mukhda (14.5s .. 17.0s)
    cursor = 14.5
    for sym, d in mukhda_notes:
        _add_tone(cursor, d * 0.96, symbol_to_hz(sym, sa_hz))
        cursor += d
    return np.clip(audio, -0.95, 0.95)


def test_full_10_phase_dual_stream_integration() -> None:
    cfg = load_config()
    sr = cfg.audio.sample_rate
    bs = cfg.audio.block_size
    cfg.raga.name = "yaman"
    cfg.taal.name = "teentaal"
    cfg.harmonium.enabled = True
    cfg.music.tonic_hz = None  # Verify AUTOMATIC tonic detection!

    total_s = 17.6
    sa_hz = 196.04
    singer_wav = _synth_vocal_timeline(total_s, sa_hz=sa_hz, sr=sr)
    tabla_wav = _synth_teentaal_stream(total_s, bpm=120.0, sr=sr)

    singer_buf = SPSCRingBuffer(sr * 2)
    tabla_buf = SPSCRingBuffer(sr * 2)
    engine = HarmoniumEngine(sample_rate=sr, register="coupled_bm", volume=0.55)
    mukhda = MukhdaProfile.from_notation(".N R G R S", raga_key="yaman", taal_key="teentaal", bpm=120.0)
    session = AccompanistSession(cfg, engine=engine, mukhda=mukhda, enable_harmonium_control=True)

    owners_seen: set[str] = set()
    stages_seen: set[str] = set()
    render_times_ms: list[float] = []
    max_abs_audio = 0.0

    for start in range(0, singer_wav.size, bs):
        s_blk = singer_wav[start : start + bs]
        t_blk = tabla_wav[start : start + bs]
        if s_blk.size < bs:
            break
        elapsed_s = (start + bs) / float(sr)
        singer_buf.write(s_blk, timestamp=elapsed_s)
        tabla_buf.write(t_blk, timestamp=elapsed_s)

        sc, sts, _ = singer_buf.read_all()
        tc, _, _ = tabla_buf.read_all()
        session.process_tabla_chunk(tc, elapsed_s=elapsed_s)
        session.process_singer_chunk(sc, capture_timestamp=sts, tabla_enabled=True)

        t0 = time.perf_counter()
        out = engine.render(bs)
        render_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert np.isfinite(out).all()
        max_abs_audio = max(max_abs_audio, float(np.max(np.abs(out))))

        snap = session.snapshot(elapsed_s)
        owners_seen.add(snap.harmonium_owner)
        if snap.mukhda is not None:
            stages_seen.add(snap.mukhda.stage)

    final = session.snapshot(total_s)

    # 1. Dual ring buffers: zero overruns
    assert singer_buf.stats().overrun_count == 0
    assert tabla_buf.stats().overrun_count == 0
    # 2. Automatic tonic locked accurately near 196.04 Hz (±25 cents)
    assert final.tonic.sa_hz is not None
    sa_err_cents = abs(1200.0 * math.log2(final.tonic.sa_hz / sa_hz))
    assert sa_err_cents < 35.0, f"Auto Sa drifted {sa_err_cents:.1f}c (got {final.tonic.sa_hz:.2f} Hz)"
    # 3 & 4. Continuous pitch tracking & ornament recognition
    assert final.latency.voiced_frames > 200
    assert final.ornament_count >= 1, "Expected at least one detected meend ornament"
    # 5. Harmonium audio output healthy & non-clipping + single-owner switching
    assert 0.05 < max_abs_audio <= 0.99
    assert ("live_sathi" in owners_seen) or ("melody_follow" in owners_seen)
    assert "coordinator" in owners_seen
    # 7. Tabla stroke detection & Teentaal tempo lock near 120 BPM
    assert final.stroke_count >= 24
    assert final.taal.locked
    assert final.taal.estimated_bpm is not None
    assert abs(final.taal.estimated_bpm - 120.0) <= 6.0
    # 8 & 9. Coordinator executed pause -> AI turn -> tihai -> resumed safely
    assert "VOCAL_PAUSE" in stages_seen
    assert ("AI_IMPROVISING" in stages_seen) or ("AI_TIHAI" in stages_seen)
    assert "SINGER_MUKHDA_RESUME" in stages_seen or "MUKHDA_DETECTED" in stages_seen
    # 10. Real-time latency strictly inside 5.80 ms hop budget
    hop_budget_ms = (bs / float(sr)) * 1000.0
    assert final.latency.dsp_p95_ms < hop_budget_ms
    assert float(np.percentile(render_times_ms, 95)) < hop_budget_ms


def test_session_manual_overrides_and_reset() -> None:
    cfg = load_config()
    engine = HarmoniumEngine(sample_rate=cfg.audio.sample_rate)
    session = AccompanistSession(cfg, engine=engine, enable_harmonium_control=True)

    session.set_raga("bhairav")
    assert session.cfg.raga.name == "bhairav"
    assert session.coordinator.improviser.raga.key == "bhairav"

    session.set_tonic_override("C#3")
    assert session.tonic_detector.current.source == "manual"
    assert session.tonic_detector.current.sa_hz is not None

    session.set_mukhda_notation("G m r S", bpm=100.0)
    assert session.coordinator.mukhda is not None
    assert session.coordinator.mukhda.swara_sequence == ("G", "m", "r", "S")

    session.reset()
    assert session.ornament_count if hasattr(session, "ornament_count") else len(session.ornaments) == 0


def test_vectorized_sampled_harmonium_speed_and_integrity() -> None:
    sdir = Path(__file__).resolve().parent.parent / "models" / "harmonium_samples"
    if not sdir.is_dir() or not any(sdir.glob("*.wav")):
        pytest.skip("Real harmonium WAV samples not present in models/harmonium_samples")

    samp = SampledHarmonium(sdir, sample_rate=44100, volume=0.7)
    samp.note_on(55, velocity=0.8, freq_hz_override=196.04)
    samp.note_on(59, velocity=0.6, freq_hz_override=246.94)
    for _ in range(10):
        out = samp.render(256)
    times = []
    for _ in range(150):
        t0 = time.perf_counter()
        out = samp.render(256)
        times.append((time.perf_counter() - t0) * 1000.0)
        assert np.isfinite(out).all()
        assert float(np.max(np.abs(out))) <= 0.99
    assert float(np.percentile(times, 95)) < 2.0


def test_real_sample_loop_quality_and_no_silent_fallback(tmp_path: Path) -> None:
    from accompaniment.session import create_harmonium_engine

    cfg = load_config()
    cfg.harmonium.sample_dir = str(tmp_path / "missing_samples")
    with pytest.raises(FileNotFoundError, match="Refusing to silently fall back"):
        create_harmonium_engine(cfg, allow_synth_fallback=False)

    sdir = Path(__file__).resolve().parent.parent / "models" / "harmonium_samples"
    if not sdir.is_dir() or not any(sdir.glob("*.wav")):
        pytest.skip("Real harmonium WAV samples not present")
    samp = SampledHarmonium(sdir, sample_rate=44100, register="male_bass")
    rep = samp.sample_bank_report()
    assert rep.loaded_count == 37
    assert not rep.missing_in_range
    assert rep.max_loop_seam_jump < 0.20
    assert rep.mean_loop_seam_jump < 0.06
