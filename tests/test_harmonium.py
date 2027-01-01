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
    follower = HarmoniumFollower(eng, mode="continuous", hold_unvoiced_s=0.055, min_confidence=0.5, onset_confirm_frames=1)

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
        onset_confirm_frames=1,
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


def test_hybrid_mode_never_autotunes_to_12tet_and_varies_dynamics() -> None:
    eng = HarmoniumEngine(sample_rate=44100, register="coupled_bm", volume=0.7)
    follower = HarmoniumFollower(eng, mode="hybrid", tuning="just", tonic_hz=240.0, onset_confirm_frames=1)

    def _pt(t: float, hz: float, vel_c_s: float = 0.0, conf: float = 0.92) -> TrajectoryPoint:
        return TrajectoryPoint(
            timestamp_s=t, voiced=True, confidence=conf,
            raw_f0_hz=hz, smoothed_f0_hz=hz, sa_hz=240.0,
            raw_cents_from_sa=1200.0 * math.log2(hz / 240.0),
            smoothed_cents_from_sa=1200.0 * math.log2(hz / 240.0),
            velocity_cents_per_s=vel_c_s, swara="G", display_symbol="G", deviation_cents=17.0,
        )

    # Deliberately off-12-TET microtonal frequency (304.2 Hz ~ halfway between 300 and 309)
    follower.update(_pt(0.00, 304.2, vel_c_s=250.0, conf=0.95))
    assert eng.state().continuous_gate is True
    assert math.isclose(eng.state().current_freq_hz, 304.2, abs_tol=0.1)

    # Ascending louder phrase vs descending quieter phrase produce non-uniform velocity
    v_up = follower._expressive_velocity(_pt(0.10, 340.0, vel_c_s=900.0, conf=0.98))
    v_down = follower._expressive_velocity(_pt(0.20, 250.0, vel_c_s=-900.0, conf=0.65))
    assert v_up > v_down + 0.04


def test_keyboard_mode_uses_just_intonation_relative_to_sa() -> None:
    eng = HarmoniumEngine(sample_rate=44100, register="male", volume=0.7)
    follower = HarmoniumFollower(eng, mode="keyboard", tuning="just", tonic_hz=240.0, onset_confirm_frames=1)

    # Sing near Shuddha Ga (Just 5/4 * 240 = 300.0 Hz, vs 12-TET 302.38 Hz)
    pt = TrajectoryPoint(
        timestamp_s=0.0, voiced=True, confidence=0.95,
        raw_f0_hz=301.0, smoothed_f0_hz=301.0, sa_hz=240.0,
        raw_cents_from_sa=392.0, smoothed_cents_from_sa=392.0,
        velocity_cents_per_s=0.0, swara="G", display_symbol="G", deviation_cents=6.0,
    )
    follower.update(pt)
    assert follower.active_key is not None
    # Internal target pitch matches Just 5/4 (300.0 Hz), NOT 12-TET 302.38 Hz!
    assert abs(follower._last_freq_hz - 300.0) < 0.05


def test_sampled_harmonium_loads_and_loops_cleanly(tmp_path: Path) -> None:
    import soundfile as sf
    from harmonium.sampler import SampledHarmonium

    sr = 44100
    t = np.arange(sr, dtype=np.float64) / float(sr)
    # Synthetic multi-sample fixture (named C4.wav, G4.wav)
    for name, hz in (("C4.wav", 261.63), ("G4.wav", 392.0)):
        sig = (0.4 * np.sin(2 * np.pi * hz * t) + 0.2 * np.sin(4 * np.pi * hz * t)).astype(np.float32)
        sf.write(str(tmp_path / name), sig, sr)

    sampler = SampledHarmonium(tmp_path, sample_rate=sr, volume=0.7)
    assert len(sampler.samples) == 2
    sampler.set_continuous_pitch(275.0, gate=True, velocity=0.9)
    out = np.concatenate([sampler.render(256) for _ in range(180)])
    assert np.all(np.isfinite(out))
    assert float(np.sqrt(np.mean(out[4096:] ** 2))) > 0.05
    # Equal-power loop crossfade prevents hard discontinuity
    assert float(np.max(np.abs(np.diff(out)))) < 0.25


def test_full_couple_plays_three_real_octaves_of_same_pitch() -> None:
    from harmonium.sampler import SampledHarmonium

    sdir = Path(__file__).resolve().parent.parent / "models" / "harmonium_samples"
    if not sdir.is_dir() or not any(sdir.glob("*.wav")):
        pytest.skip("Real harmonium WAV samples not present")
    samp = SampledHarmonium(sdir, sample_rate=44100, register="coupled_all", volume=0.7)
    # C3 (48) -> C2 (36) + C3 (48) + C4 (60)
    samp.note_on(48, velocity=0.8)
    active = {v.midi_note for v in samp._voices if v.active}
    assert active == {48, 1048, 2048}
    out = np.concatenate([samp.render(256) for _ in range(100)])
    assert np.all(np.isfinite(out))
    assert float(np.sqrt(np.mean(out[4096:] ** 2))) > 0.05
    samp.note_off(48)
    assert all(not v.gate for v in samp._voices if v.active)

    # G3 (55, where G4 > E4) -> G1 (31) + G2 (43) + G3 (55), zero upward chipmunk shift!
    samp2 = SampledHarmonium(sdir, sample_rate=44100, register="coupled_all", volume=0.7)
    samp2.note_on(55, velocity=0.8)
    active2 = {v.midi_note for v in samp2._voices if v.active}
    assert active2 == {55, 1055, 3055}


def test_follower_ignores_stray_blips_and_harmonic_bleed() -> None:
    eng = HarmoniumEngine(sample_rate=44100, register="male", volume=0.7)
    follower = HarmoniumFollower(
        eng,
        mode="keyboard",
        tuning="just",
        tonic_hz=240.0,
        min_confidence=0.72,
        onset_confirm_frames=4,
        self_echo_guard=True,
    )

    def _pt(t: float, hz: float, conf: float = 0.90) -> TrajectoryPoint:
        return TrajectoryPoint(
            timestamp_s=t, voiced=(hz > 0), confidence=conf if hz > 0 else 0.0,
            raw_f0_hz=hz, smoothed_f0_hz=hz, sa_hz=240.0,
            raw_cents_from_sa=0.0, smoothed_cents_from_sa=0.0,
            velocity_cents_per_s=0.0, swara="S" if hz > 0 else None,
            display_symbol="S" if hz > 0 else None, deviation_cents=0.0,
        )

    # 1-3 stray noisy frames must NOT trigger a random harmonium note
    for i in range(3):
        follower.update(_pt(i * 0.006, 240.0, conf=0.85))
    assert follower.active_key is None

    # 4th consecutive confident frame triggers Sa cleanly
    follower.update(_pt(0.018, 240.0, conf=0.88))
    sa_key = follower.active_key
    assert sa_key is not None

    # Speaker-to-mic harmonic/octave bleed (480 Hz = 2x, 720 Hz = 3x) must NOT hijack the key
    follower.update(_pt(0.15, 480.0, conf=0.92))
    assert follower.active_key == sa_key
    follower.update(_pt(0.20, 720.0, conf=0.92))
    assert follower.active_key == sa_key

    # Silence after note releases cleanly
    follower.update(_pt(0.30, 0.0))
    assert follower.active_key is None


def test_demo_wav_and_render_latency_budget(tmp_path: Path) -> None:
    out_wav = render_demo_wav(tmp_path / "demo.wav", sa_hz=240.0, register="coupled_bm")
    assert out_wav.exists() and out_wav.stat().st_size > 200_000

    eng = HarmoniumEngine(sample_rate=44100, register="coupled_all", volume=0.7)
    eng.note_on(60, 0.9)
    eng.note_on(67, 0.8)
    for _ in range(3):
        eng.render(256)
    times_ms = []
    for _ in range(40):
        t0 = time.perf_counter()
        eng.render(256)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times_ms))
    # Must stay below 256 / 44100 s = 5.80 ms real-time block budget
    assert mean_ms < 5.5, f"Render too slow for real-time: mean={mean_ms:.2f} ms"
    assert math.isclose(midi_to_hz(69.0), 440.0)
