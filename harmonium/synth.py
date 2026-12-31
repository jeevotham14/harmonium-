"""Hybrid acoustic-inspired digital harmonium synthesizer.

Upgraded synthesis model addressing electronic / sterile / autotuned artifacts:
1. Per-reed individuality (deterministic micro-variation in detuning, spectral
   brightness, and attack speech per key so notes are never sterile clones).
2. Staggered brass-reed partial phases + subtle tongue inharmonicity
   (`f_k = k * f0 * sqrt(1 + B * k^2)` with tiny physical `B`), avoiding the
   harsh buzzy crest factor of phase-aligned integer sine sums.
3. Dynamic harmonic bloom on attack (fundamental speaks first, upper nasal
   partials swell over ~18-35 ms) and faster upper-partial damping on release
   (physical brass-tongue + felt-pallet behavior).
4. Register-dependent reed inertia (heavier Mandra/Bass tongues speak slower;
   lighter Taar/Female tongues speak crisper).
5. Organic multi-rate bellows pressure breathing modulating both amplitude and
   subtle upper-harmonic warmth (eliminating dead-flat organ sustain).
6. Subtle felt key-press thump, air-valve puff, and quiet release pallet cutoff.
7. Separate continuous pitch control (`set_continuous_pitch`, zero snapping)
   and polyphonic MIDI/just-ratio control (`note_on`, `note_off`, `set_pitch_bend`).

Note: Pure synthesis approximates acoustic harmonium physics; for maximum
realism, pair with real multi-sampled harmonium WAV recordings using
`harmonium.sampler.SampledHarmonium`.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfilt

from .registers import HarmoniumRegister, get_register


def midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


_NUM_HARMONICS = 28
_HARMONIC_ORDERS = np.arange(1, _NUM_HARMONICS + 1, dtype=np.float64)


def _build_reed_spectrum() -> np.ndarray:
    """Measured-inspired brass free-reed partial amplitudes (calibrated to real harmonium reference).

    Matches the strong H2..H6 body observed in `models/harmonium_samples/notes_catalog.json`
    (C3/G3/C4/E4 reference recordings), rolling off smoothly above ~2 kHz.
    """
    profile = [
        1.00, 0.90, 0.78, 0.72, 0.56, 0.62, 0.28, 0.42, 0.24, 0.26,
        0.14, 0.19, 0.10, 0.08, 0.06, 0.05, 0.04, 0.032, 0.025, 0.020,
        0.016, 0.013, 0.010, 0.008, 0.006, 0.005, 0.004, 0.003,
    ]
    return np.array(profile, dtype=np.float64)


_BASE_HARMONIC_AMPS = _build_reed_spectrum()

# Fixed pseudo-random staggered starting phases (removes harsh sawtooth crest factor)
_PHASE_RNG = np.random.default_rng(7711)
_PARTIAL_PHASE_OFFSETS = _PHASE_RNG.uniform(0.0, 2.0 * math.pi, size=_NUM_HARMONICS)
_PARTIAL_PHASE_OFFSETS[0] = 0.0  # Keep fundamental anchored cleanly


def _peaking_biquad(freq_hz: float, q: float, gain_db: float, sr: float) -> np.ndarray:
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * max(20.0, min(freq_hz, sr * 0.45)) / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(q, 0.1))

    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_lin
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _reed_individuality(freq_hz: float) -> tuple[float, float, float]:
    """Deterministic subtle per-reed character `(detune_cents, bright_mult, inertia_mult)`."""
    note_bucket = int(round(69.0 + 12.0 * math.log2(max(freq_hz, 40.0) / 440.0)))
    # Lightweight deterministic hash in [-1, 1]
    h1 = math.sin(note_bucket * 12.9898 + 1.23) * 43758.5453
    r1 = 2.0 * (h1 - math.floor(h1)) - 1.0
    h2 = math.sin(note_bucket * 78.233 + 4.56) * 19341.123
    r2 = 2.0 * (h2 - math.floor(h2)) - 1.0
    h3 = math.sin(note_bucket * 39.425 + 7.89) * 28473.611
    r3 = 2.0 * (h3 - math.floor(h3)) - 1.0

    # Register-dependent physical reed inertia: lower reeds are heavier brass -> slower attack
    reg_inertia = max(0.72, min(1.55, (261.63 / max(freq_hz, 65.0)) ** 0.30))
    return r1 * 1.35, 1.0 + r2 * 0.08, reg_inertia * (1.0 + r3 * 0.12)


@dataclass(frozen=True)
class HarmoniumState:
    active_voices: int
    continuous_gate: bool
    current_freq_hz: float
    register: str
    volume: float
    timbre: float
    pitch_bend_semitones: float
    peak_level: float


class _HarmoniumVoice:
    """Single harmonium voice with reed inertia, harmonic bloom, and release damping."""

    def __init__(self, sample_rate: int, max_layers: int = 4) -> None:
        self.sr = float(sample_rate)
        self.active = False
        self.midi_note: Optional[int] = None
        self.is_continuous = False
        self.gate = False

        self.target_freq_hz = 240.0
        self.current_freq_hz = 240.0
        self.velocity = 0.0
        self.detune_jitter_c = 0.0
        self.bright_mult = 1.0
        self.inertia_mult = 1.0

        # ADSR & onset/release transient state
        self.env = 0.0
        self.env_stage = "idle"
        self.age_samples = 0
        self.release_samples = 0

        # Continuous phase accumulators per reed layer (rad)
        self.phases = np.zeros(max_layers, dtype=np.float64)

    def note_on(
        self,
        midi_note: Optional[int],
        freq_hz: float,
        velocity: float,
        is_continuous: bool = False,
        snap_pitch: bool = False,
    ) -> None:
        was_idle = not self.active or self.env < 1e-4
        self.active = True
        self.midi_note = midi_note
        self.is_continuous = is_continuous
        self.gate = True
        self.target_freq_hz = max(30.0, min(freq_hz, self.sr * 0.40))
        self.velocity = max(0.0, min(1.0, velocity))
        self.detune_jitter_c, self.bright_mult, self.inertia_mult = _reed_individuality(
            self.target_freq_hz
        )
        if was_idle or snap_pitch:
            self.current_freq_hz = self.target_freq_hz
        if self.env_stage in ("idle", "release"):
            self.env_stage = "attack"
            self.release_samples = 0
            if was_idle:
                self.age_samples = 0

    def set_pitch(self, freq_hz: float, velocity: Optional[float] = None) -> None:
        self.target_freq_hz = max(30.0, min(freq_hz, self.sr * 0.40))
        if velocity is not None:
            self.velocity = max(0.0, min(1.0, velocity))

    def note_off(self) -> None:
        self.gate = False
        if self.env_stage not in ("idle", "release"):
            self.env_stage = "release"
            self.release_samples = 0

    def kill(self) -> None:
        self.active = False
        self.gate = False
        self.env = 0.0
        self.env_stage = "idle"
        self.age_samples = 0
        self.release_samples = 0
        self.midi_note = None


class HarmoniumEngine:
    """Real-time hybrid acoustic-inspired harmonium synthesizer."""

    def __init__(
        self,
        sample_rate: int = 44100,
        register: str = "coupled_bm",
        volume: float = 0.60,
        timbre: float = 0.60,
        attack_ms: float = 24.0,
        decay_ms: float = 65.0,
        sustain_level: float = 0.90,
        release_ms: float = 115.0,
        pitch_glide_ms: float = 12.0,
        breath_noise_level: float = 0.018,
        key_click_level: float = 0.055,
        inharmonicity: float = 2.5e-5,
        max_polyphony: int = 8,
        seed: int = 101,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = int(sample_rate)
        self._sr = float(sample_rate)

        self._lock = threading.Lock()
        self._register: HarmoniumRegister = get_register(register)
        self._volume = float(np.clip(volume, 0.0, 1.0))
        self._smoothed_volume = self._volume
        self._timbre = float(np.clip(timbre, 0.0, 1.0))
        self._pitch_bend_semitones = 0.0
        self._bellows = 1.0
        self._last_peak = 0.0

        self.attack_ms = float(max(2.0, attack_ms))
        self.decay_ms = float(max(5.0, decay_ms))
        self.sustain_level = float(np.clip(sustain_level, 0.1, 1.0))
        self.release_ms = float(max(8.0, release_ms))
        self.pitch_glide_ms = float(max(1.0, pitch_glide_ms))
        self.breath_noise_level = float(np.clip(breath_noise_level, 0.0, 0.15))
        self.key_click_level = float(np.clip(key_click_level, 0.0, 0.4))
        self.inharmonicity = float(np.clip(inharmonicity, 0.0, 2e-4))

        self._cont_voice = _HarmoniumVoice(sample_rate, max_layers=4)
        self._midi_voices = [_HarmoniumVoice(sample_rate, max_layers=4) for _ in range(max_polyphony)]
        self._rng = np.random.default_rng(seed)

        # Stateful wooden-body formant EQ & bellows-air bandpass
        self._body_sos = self._build_body_sos(self._timbre)
        self._body_zi = np.zeros((self._body_sos.shape[0], 2), dtype=np.float64)
        self._air_sos = butter(
            2,
            [380.0 / (0.5 * self._sr), 2300.0 / (0.5 * self._sr)],
            btype="band",
            output="sos",
        )
        self._air_zi = np.zeros((self._air_sos.shape[0], 2), dtype=np.float64)
        self._slow_lfo_phase = 0.0
        self._bellows_phase1 = 0.0
        self._bellows_phase2 = 0.7

    def _build_body_sos(self, timbre: float) -> np.ndarray:
        """3-band wooden harmonium formant filter calibrated to real harmonium reference (~1.0-1.3 kHz centroid)."""
        cavity = _peaking_biquad(280.0, q=1.2, gain_db=3.2 - 0.8 * timbre, sr=self._sr)
        nasal = _peaking_biquad(820.0 + 140.0 * timbre, q=1.7, gain_db=2.0 + 2.8 * timbre, sr=self._sr)
        edge = _peaking_biquad(1550.0 + 350.0 * timbre, q=1.6, gain_db=0.5 + 2.5 * timbre, sr=self._sr)
        # Real harmonium rolloff_85 measured at ~1800-2200 Hz -> gentle cabinet LP keeps warmth without fizz
        lp_cutoff = 1950.0 + 1350.0 * timbre
        lp = butter(2, min(lp_cutoff, self._sr * 0.43) / (0.5 * self._sr), btype="low", output="sos")
        return np.vstack([cavity, nasal, edge, lp])

    # ---- Real-time safe parameter controls ----

    def set_volume(self, volume: float) -> None:
        with self._lock:
            self._volume = float(np.clip(volume, 0.0, 1.0))

    def set_timbre(self, timbre: float) -> None:
        t = float(np.clip(timbre, 0.0, 1.0))
        with self._lock:
            if abs(t - self._timbre) > 1e-3:
                self._timbre = t
                new_sos = self._build_body_sos(t)
                if new_sos.shape == self._body_sos.shape:
                    self._body_sos = new_sos
                else:
                    self._body_sos = new_sos
                    self._body_zi = np.zeros((new_sos.shape[0], 2), dtype=np.float64)

    def set_register(self, register: str) -> None:
        reg = get_register(register)
        with self._lock:
            self._register = reg

    def set_bellows(self, pressure: float) -> None:
        with self._lock:
            self._bellows = float(np.clip(pressure, 0.0, 1.25))

    def set_pitch_bend(self, semitones: float) -> None:
        with self._lock:
            self._pitch_bend_semitones = float(np.clip(semitones, -12.0, 12.0))

    # ---- Continuous pitch control API (unquantized, no autotune!) ----

    def set_continuous_pitch(
        self,
        freq_hz: float,
        gate: bool,
        velocity: float = 0.85,
        snap_pitch: bool = False,
    ) -> None:
        with self._lock:
            if gate and freq_hz > 25.0:
                if not self._cont_voice.active or not self._cont_voice.gate:
                    self._cont_voice.note_on(
                        midi_note=None,
                        freq_hz=freq_hz,
                        velocity=velocity,
                        is_continuous=True,
                        snap_pitch=snap_pitch or (not self._cont_voice.active),
                    )
                else:
                    self._cont_voice.set_pitch(freq_hz, velocity=velocity)
            else:
                self._cont_voice.note_off()

    # ---- MIDI / arbitrary-frequency polyphonic control API ----

    def note_on(
        self,
        midi_note: int,
        velocity: float = 0.85,
        freq_hz_override: Optional[float] = None,
    ) -> None:
        """Trigger a harmonium key (supports custom Just-Intonation/shruti `freq_hz_override`)."""
        freq_hz = float(freq_hz_override) if freq_hz_override is not None else midi_to_hz(float(midi_note))
        with self._lock:
            chosen = next((v for v in self._midi_voices if v.midi_note == midi_note), None)
            if chosen is None:
                chosen = next((v for v in self._midi_voices if not v.active), None)
            if chosen is None:
                chosen = min(self._midi_voices, key=lambda v: v.env)
            chosen.note_on(midi_note=midi_note, freq_hz=freq_hz, velocity=velocity, snap_pitch=True)

    def note_off(self, midi_note: int) -> None:
        with self._lock:
            for v in self._midi_voices:
                if v.midi_note == midi_note and v.gate:
                    v.note_off()

    def all_notes_off(self) -> None:
        with self._lock:
            self._cont_voice.note_off()
            for v in self._midi_voices:
                v.note_off()

    def silence_immediately(self) -> None:
        with self._lock:
            self._cont_voice.kill()
            for v in self._midi_voices:
                v.kill()
            self._body_zi.fill(0.0)
            self._air_zi.fill(0.0)

    def state(self) -> HarmoniumState:
        with self._lock:
            active_midi = sum(1 for v in self._midi_voices if v.active)
            active_cont = 1 if self._cont_voice.active else 0
            return HarmoniumState(
                active_voices=active_midi + active_cont,
                continuous_gate=self._cont_voice.gate,
                current_freq_hz=self._cont_voice.current_freq_hz if self._cont_voice.active else 0.0,
                register=self._register.name,
                volume=self._volume,
                timbre=self._timbre,
                pitch_bend_semitones=self._pitch_bend_semitones,
                peak_level=self._last_peak,
            )

    # ---- Per-block audio rendering ----

    def _compute_env_block(self, voice: _HarmoniumVoice, n: int) -> np.ndarray:
        """Advance register-weighted ADSR smoothly sample-by-sample."""
        env = np.empty(n, dtype=np.float64)
        eff_attack_ms = self.attack_ms * voice.inertia_mult
        eff_release_ms = self.release_ms * (0.75 + 0.25 * voice.inertia_mult)
        atk_step = 1.0 / max(1.0, (eff_attack_ms * 0.001) * self._sr)
        dec_step = (1.0 - self.sustain_level) / max(1.0, (self.decay_ms * 0.001) * self._sr)
        rel_coeff = math.exp(-1.0 / max(1.0, (eff_release_ms * 0.001) * self._sr * 0.35))

        e = voice.env
        stage = voice.env_stage
        sus = self.sustain_level

        for i in range(n):
            if stage == "attack":
                # Smooth concave-to-linear rise models brass tongue building oscillation
                e += atk_step * (0.65 + 0.70 * (1.0 - e))
                if e >= 1.0:
                    e = 1.0
                    stage = "decay"
            elif stage == "decay":
                e -= dec_step
                if e <= sus:
                    e = sus
                    stage = "sustain"
            elif stage == "sustain":
                e = sus
            elif stage == "release":
                e *= rel_coeff
                if e < 1e-4:
                    e = 0.0
                    stage = "idle"
            else:
                e = 0.0
            env[i] = e

        voice.env = e
        voice.env_stage = stage
        if stage == "idle":
            voice.active = False
            voice.midi_note = None
        return env

    def _render_voice(
        self,
        voice: _HarmoniumVoice,
        n: int,
        reg: HarmoniumRegister,
        timbre: float,
        bend_mult: float,
        lfo_cents: np.ndarray,
        bellows_level: float,
    ) -> np.ndarray:
        age0 = voice.age_samples
        rel0 = voice.release_samples
        was_releasing = voice.env_stage == "release"
        env = self._compute_env_block(voice, n)
        voice.age_samples = age0 + n
        if was_releasing or voice.env_stage == "release":
            voice.release_samples = rel0 + n
        if not np.any(env > 0.0):
            return np.zeros(n, dtype=np.float64)

        # Smooth exponential per-sample pitch glide (zero zipper noise / abrupt jumps)
        target = voice.target_freq_hz * bend_mult
        start_f = voice.current_freq_hz
        idx = np.arange(1, n + 1, dtype=np.float64)
        if abs(target - start_f) < 1e-3:
            freq_curve = np.full(n, target, dtype=np.float64)
            voice.current_freq_hz = target
        else:
            glide_tau_s = self.pitch_glide_ms * 0.001
            coeff = np.exp(-idx / max(1.0, glide_tau_s * self._sr))
            freq_curve = target + (start_f - target) * coeff
            voice.current_freq_hz = float(freq_curve[-1])

        # Brass-reed onset pitch catch (heavier reeds catch slightly slower)
        t_age_s = (age0 + np.arange(n, dtype=np.float64)) / self._sr
        speech_tau = 0.011 * voice.inertia_mult
        speech_cents = -9.5 * np.exp(-t_age_s / max(speech_tau, 0.004)) if age0 < int(0.09 * self._sr) else 0.0
        # Slight fixed reed individuality only in discrete key mode (never shift continuous tracking!)
        indiv_c = 0.0 if voice.is_continuous else voice.detune_jitter_c
        freq_curve = freq_curve * (2.0 ** ((lfo_cents + speech_cents + indiv_c) / 1200.0))

        # Dynamic harmonic bloom: upper partials swell slightly slower than fundamental on attack,
        # and damp slightly faster on release (real brass-tongue physics!)
        eff_timbre = float(np.clip(timbre * voice.bright_mult * (0.85 + 0.18 * bellows_level), 0.05, 1.0))
        tilt_exp = 0.78 - eff_timbre * 0.62
        base_tilt = _HARMONIC_ORDERS ** (-0.45 * tilt_exp)

        # Scalar bloom factors evaluated per block (smooth over 18-35 ms)
        mid_age_s = (age0 + 0.5 * n) / self._sr
        bloom_rates = 1.0 - np.exp(-mid_age_s / (0.008 + 0.0022 * (_HARMONIC_ORDERS - 1.0) * voice.inertia_mult))
        if voice.env_stage == "release":
            mid_rel_s = (rel0 + 0.5 * n) / self._sr
            rel_damp = np.exp(-mid_rel_s / np.maximum(0.025, 0.095 / (1.0 + 0.10 * (_HARMONIC_ORDERS - 1.0))))
        else:
            rel_damp = np.ones(_NUM_HARMONICS, dtype=np.float64)

        voice_out = np.zeros(n, dtype=np.float64)
        nyq_limit = 0.44 * self._sr
        layer_norm = max(1.0, sum(layer.gain for layer in reg.layers))

        # Subtle physical brass-tongue inharmonicity ratio per partial
        inharm_ratio = np.sqrt(1.0 + self.inharmonicity * (_HARMONIC_ORDERS ** 2))

        for l_idx, layer in enumerate(reg.layers):
            layer_freq = freq_curve * (2.0 ** (layer.octave_shift + layer.detune_cents / 1200.0))
            dphi = (2.0 * math.pi / self._sr) * layer_freq
            phase_vec = voice.phases[l_idx] + np.cumsum(dphi)
            voice.phases[l_idx] = float(phase_vec[-1] % (2.0 * math.pi))

            max_f = float(np.max(layer_freq))
            fade = np.clip((nyq_limit - (_HARMONIC_ORDERS * max_f)) / (0.08 * self._sr), 0.0, 1.0)
            amps = (
                _BASE_HARMONIC_AMPS
                * base_tilt
                * (layer.brightness ** (0.35 * (_HARMONIC_ORDERS - 1.0)))
                * bloom_rates
                * rel_damp
                * fade
            )
            active_idx = np.flatnonzero(amps > 1e-4)
            if active_idx.size == 0:
                continue

            sig = np.zeros(n, dtype=np.float64)
            for k in active_idx:
                order = (k + 1) * inharm_ratio[k]
                sig += amps[k] * np.sin(order * phase_vec + _PARTIAL_PHASE_OFFSETS[k])
            voice_out += (layer.gain / layer_norm) * sig

        # Soft felt-padded wooden key thump + gentle air-valve puff (attack)
        onset_sig = np.zeros(n, dtype=np.float64)
        if self.key_click_level > 0.0 and age0 < int(0.035 * self._sr):
            soft_in = 1.0 - np.exp(-t_age_s / 0.0014)
            thump = soft_in * np.exp(-t_age_s / 0.0052) * np.sin(2.0 * math.pi * 160.0 * t_age_s)
            puff = soft_in * np.exp(-t_age_s / 0.010) * self._rng.standard_normal(n) * 0.24
            onset_sig = (thump + puff) * (self.key_click_level * voice.velocity)

        # Quiet felt-pallet cutoff puff on release
        if self.key_click_level > 0.0 and was_releasing and rel0 < int(0.018 * self._sr):
            t_rel = (rel0 + np.arange(n, dtype=np.float64)) / self._sr
            rel_puff = np.exp(-t_rel / 0.006) * self._rng.standard_normal(n) * 0.14
            onset_sig = onset_sig + rel_puff * (self.key_click_level * 0.45)

        return ((voice_out * 0.34) * env * voice.velocity) + onset_sig

    def render(self, num_frames: int) -> np.ndarray:
        """Render `num_frames` mono float32 harmonium audio samples."""
        if num_frames <= 0:
            return np.empty(0, dtype=np.float32)

        with self._lock:
            reg = self._register
            target_vol = self._volume
            timbre = self._timbre
            bend_mult = 2.0 ** (self._pitch_bend_semitones / 12.0)
            bellows = self._bellows
            voices = [self._cont_voice] + self._midi_voices
            active_voices = [v for v in voices if v.active]

            # Organic pitch drift + dual-rate bellows breathing swell
            t_idx = np.arange(num_frames, dtype=np.float64)
            lfo_dphi = 2.0 * math.pi * 0.21 / self._sr
            lfo_phase = self._slow_lfo_phase + t_idx * lfo_dphi
            self._slow_lfo_phase = float((self._slow_lfo_phase + num_frames * lfo_dphi) % (2.0 * math.pi))
            lfo_cents = 0.55 * np.sin(lfo_phase)

            p1 = 2.0 * math.pi * 0.34 / self._sr
            p2 = 2.0 * math.pi * 0.87 / self._sr
            bp1 = self._bellows_phase1 + t_idx * p1
            bp2 = self._bellows_phase2 + t_idx * p2
            self._bellows_phase1 = float((self._bellows_phase1 + num_frames * p1) % (2.0 * math.pi))
            self._bellows_phase2 = float((self._bellows_phase2 + num_frames * p2) % (2.0 * math.pi))
            bellows_curve = bellows * (1.0 + 0.055 * np.sin(bp1) + 0.025 * np.sin(bp2))
            bellows_mean = float(np.mean(bellows_curve))

            mix = np.zeros(num_frames, dtype=np.float64)
            total_env = 0.0
            for v in active_voices:
                mix += self._render_voice(
                    v, num_frames, reg, timbre, bend_mult, lfo_cents, bellows_mean
                )
                total_env = max(total_env, v.env * v.velocity)

            if len(active_voices) > 1:
                mix *= 1.0 / math.sqrt(min(len(active_voices), 4) * 0.65)

            # Subtle bellows air breath gated by active note energy
            if total_env > 1e-4 and self.breath_noise_level > 0.0:
                raw_noise = self._rng.standard_normal(num_frames)
                breath, self._air_zi = sosfilt(self._air_sos, raw_noise, zi=self._air_zi)
                mix += breath * (self.breath_noise_level * total_env * bellows_mean)

            # Stateful 3-band wooden-body formant EQ
            body_out, self._body_zi = sosfilt(self._body_sos, mix * bellows_curve, zi=self._body_zi)

            # Smooth volume ramp across block (zero zipper noise)
            vol_curve = np.linspace(self._smoothed_volume, target_vol, num_frames, dtype=np.float64)
            self._smoothed_volume = target_vol

            # Warm brass-reed asymmetric saturation
            driven = body_out * 1.40
            shaped = np.tanh(driven + 0.08 * (driven ** 2)) * vol_curve
            out = np.clip(shaped, -0.98, 0.98).astype(np.float32)
            self._last_peak = float(np.max(np.abs(out))) if out.size else 0.0
            return out
