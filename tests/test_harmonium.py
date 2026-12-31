"""Unit and acoustic-continuity tests for Phase 4 Digital Harmonium Engine."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from config.settings import PitchConfig
from harmonium.follower import HarmoniumFollower
from harmonium.output import render_demo_wav
from harmonium.registers import REGISTERS, get_register
from harmonium.synth import HarmoniumEngine, midi_to_hz
from pitch.trajectory import TrajectoryPoint
from pitch.yin_detector import YinPitchDetector


def _spectral_centroid(sig: np.ndarray, sr: int) -> float:
    win = np.hanning(sig.size)
    mag = np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / sr)
    return float(np.sum(freqs * mag) / max(np.sum(mag), 1e-12))


def _render_blocks(engine: HarmoniumEngine, total_samples: int, block: int = 256) -> np.ndarray:
    chunks = []
    pos = 0
    while pos < total_samples:
        n = min(block, total_samples - pos)
        chunks.append(engine.render(n))
        pos += n
    return np.concatenate(chunks)


def test_all_registers_render_cleanly_and_shift_octave() -> None:
    sr = 44100
    centroids: dict[str, float] = {}
    for name in REGISTERS:
        eng = HarmoniumEngine(sample_rate=sr, register=name, volume=0.7, timbre=0.55)
        eng.set_continuous_pitch(240.0, gate=True, velocity=0.9)
        sig = _render_blocks(eng, 8192)
        assert np.all(np.isfinite(sig))
        assert np.max(np.abs(sig)) <= 0.98
        assert np.sqrt(np.mean(sig * sig)) > 0.02
        centroids[name] = _spectral_centroid(sig[2048:], sr)

    assert centroids["bass"] < centroids["male"] < centroids["female"]
    with pytest.raises(ValueError):
        get_register("nonexistent_register")


def test_adsr_attack_sustain_release_without_clicks() -> None:
    sr = 44100
    eng = HarmoniumEngine(
        sample_rate=sr,
        register="male",
        volume=0.8,
        attack_ms=30.0,
        decay_ms=40.0,
        sustain_level=0.85,
        release_ms=120.0,
    )
    # Idle silence
    idle = _render_blocks(eng, 1024)
    assert np.max(np.abs(idle)) == 0.0

    # Attack + sustain
    eng.note_on(60, velocity=0.9)
    on_sig = _render_blocks(eng, int(0.25 * sr))
    start_rms = float(np.sqrt(np.mean(on_sig[:128] ** 2)))
    sustain_rms = float(np.sqrt(np.mean(on_sig[-2048:] ** 2)))
    assert sustain_rms > start_rms * 3.0

    # Smooth release fades to silence
    eng.note_off(60)
    rel_sig = _render_blocks(eng, int(0.45 * sr))
    tail_rms = float(np.sqrt(np.mean(rel_sig[-1024:] ** 2)))
    assert tail_rms < 1e-3
    assert eng.state().active_voices == 0


def test_continuous_meend_and_pitch_bend_are_click_free_and_on_pitch() -> None:
    sr = 44100
    block = 256
    eng = HarmoniumEngine(sample_rate=sr, register="male", volume=0.75, pitch_glide_ms=8.0)

    # Smooth continuous meend from Sa (240 Hz) to Pa (360 Hz)
    chunks = []
    num_blocks = 80
    for b in range(num_blocks):
        frac = b / float(num_blocks - 1)
        hz = 240.0 * (1.5 ** frac)
        eng.set_continuous_pitch(hz, gate=True, velocity=0.9)
        chunks.append(eng.render(block))
    audio = np.concatenate(chunks)

    # No sudden clicks across block boundaries (boundary step comparable to intra-block brass edge)
    diffs = np.abs(np.diff(audio))
    boundary_max = float(np.max(diffs[block - 1 :: block]))
    interior_max = float(np.max(diffs))
    assert boundary_max <= interior_max * 1.05 and boundary_max < 0.35, (
        f"Block-boundary discontinuity: boundary_max={boundary_max:.3f}, interior_max={interior_max:.3f}"
    )

    # Verify pitch using our own YIN detector: start near 240 Hz, mid near 294 Hz, end near 360 Hz
    yin = YinPitchDetector(sr, PitchConfig(frame_size=2048, hop_size=256))
    est_start = yin.detect(audio[1024 : 1024 + 2048])
    est_mid = yin.detect(audio[len(audio) // 2 - 1024 : len(audio) // 2 + 1024])
    est_end = yin.detect(audio[-2560 : -512])
    assert est_start.voiced and abs(1200.0 * math.log2(est_start.f0_hz / 245.0)) < 50.0
    assert est_mid.voiced and est_start.f0_hz + 25.0 < est_mid.f0_hz < est_end.f0_hz - 25.0
    assert est_end.voiced and abs(1200.0 * math.log2(est_end.f0_hz / 355.0)) < 50.0


def test_midi_polyphony_pitch_bend_and_controls() -> None:
    sr = 44100
    eng = HarmoniumEngine(sample_rate=sr, register="coupled_bm", volume=0.7, timbre=0.2)
    eng.note_on(60, 0.8)  # C4
    eng.note_on(64, 0.8)  # E4
    eng.note_on(67, 0.8)  # G4
    assert eng.state().active_voices == 3

    dark_sig = _render_blocks(eng, 8192)
    assert np.max(np.abs(dark_sig)) <= 0.98

    eng.set_timbre(0.95)
    bright_sig = _render_blocks(eng, 8192)
    assert _spectral_centroid(bright_sig[2048:], sr) > _spectral_centroid(dark_sig[2048:], sr)

    eng.set_pitch_bend(2.0)  # bend triad up by a whole tone
    bent_sig = _render_blocks(eng, 4096)
    assert np.all(np.isfinite(bent_sig))
    assert eng.state().pitch_bend_semitones == 2.0

    eng.set_volume(0.0)
    muted = _render_blocks(eng, 2048)
    # First block ramps smoothly to 0 (click-free); subsequent blocks are exact silence
    assert float(np.max(np.abs(muted[256:]))) < 1e-4

    eng.note_off(64)
    eng.all_notes_off()
    _render_blocks(eng, int(0.45 * sr))
    assert eng.state().active_voices == 0


def test_harmonium_follower_hysteresis_and_release() -> None:
    eng = HarmoniumEngine(sample_rate=44100, register="male", volume=0.7)
    follower = HarmoniumFollower(eng, mode="continuous", hold_unvoiced_s=0.055, min_confidence=0.5)

    def _pt(t: float, voiced: bool, hz: float = 240.0) -> TrajectoryPoint:
        return TrajectoryPoint(
            timestamp_s=t, voiced=voiced, confidence=0.95 if voiced else 0.0,
            raw_f0_hz=hz if voiced else 0.0, smoothed_f0_hz=hz if voiced else 0.0,
            sa_hz=240.0, raw_cents_from_sa=0.0, smoothed_cents_from_sa=0.0,
            velocity_cents_per_s=0.0, swara="S" if voiced else None,
            display_symbol="S" if voiced else None, deviation_cents=0.0,
        )

    follower.update(_pt(0.0, True, 240.0))
    assert eng.state().continuous_gate is True

    # Brief 20 ms unvoiced dip must keep gate open (no choppy re-attack)
    follower.update(_pt(0.02, False))
    assert eng.state().continuous_gate is True

    # Sustained unvoiced > 55 ms releases smoothly
    follower.update(_pt(0.12, False))
    assert eng.state().continuous_gate is False


def test_harmonium_follower_keyboard_mode_plays_separate_discrete_keys() -> None:
    eng = HarmoniumEngine(sample_rate=44100, register="coupled_bm", volume=0.7)
    follower = HarmoniumFollower(
        eng,
        mode="keyboard",
        key_hysteresis_cents=22.0,
        min_note_hold_s=0.03,
        min_confidence=0.5,
    )

    def _pt(t: float, hz: float) -> TrajectoryPoint:
        return TrajectoryPoint(
            timestamp_s=t, voiced=True, confidence=0.95,
            raw_f0_hz=hz, smoothed_f0_hz=hz, sa_hz=261.63,
            raw_cents_from_sa=0.0, smoothed_cents_from_sa=0.0,
            velocity_cents_per_s=0.0, swara="S", display_symbol="S", deviation_cents=0.0,
        )

    # C4 (MIDI 60) stays latched even with ±35c vibrato (zero chatter, zero pitch bend!)
    follower.update(_pt(0.00, 261.63))
    assert follower.active_key == 60
    assert eng.state().continuous_gate is False
    follower.update(_pt(0.08, 261.63 * (2.0 ** (35.0 / 1200.0))))
    assert follower.active_key == 60

    # Moving clearly to E4 (Ga, MIDI 64) presses a separate key cleanly
    follower.update(_pt(0.15, 329.63))
    assert follower.active_key == 64

    # Settling on D4 (Re, MIDI 62) switches cleanly to the Re key (discrete kan phrasing!)
    follower.update(_pt(0.24, 293.66))
    assert follower.active_key == 62
    assert eng.state().continuous_gate is False


def test_demo_wav_and_render_latency_budget(tmp_path: Path) -> None:
    out_wav = render_demo_wav(tmp_path / "demo.wav", sa_hz=240.0, register="coupled_bm")
    assert out_wav.exists() and out_wav.stat().st_size > 200_000

    eng = HarmoniumEngine(sample_rate=44100, register="coupled_all", volume=0.7)
    eng.note_on(60, 0.9)
    eng.note_on(67, 0.8)
    times_ms = []
    for _ in range(40):
        t0 = time.perf_counter()
        eng.render(256)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times_ms))
    # Must stay well below 256 / 44100 s = 5.80 ms real-time block budget
    assert mean_ms < 5.0, f"Render too slow for real-time: mean={mean_ms:.2f} ms"
    assert math.isclose(midi_to_hz(69.0), 440.0)
