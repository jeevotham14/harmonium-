"""Hybrid digital harmonium synthesizer with continuous pitch & MIDI-like control.

Physical-inspired Indian harmonium model (pure NumPy/SciPy):
1. Asymmetric free-reed harmonic synthesis (28 band-limited partials with slight
   odd-harmonic emphasis characteristic of a rectangular brass tongue oscillating
   in a narrow wooden slot) + authentic coupled-reed detuning shimmer (~4-7 cents).
2. Key-onset transient articulation:
   - Subtle brass-reed speech pitch catch (-10c -> 0c over ~16 ms)
   - Soft wooden key-felt thump (~6 ms damped body impulse)
   - Brief air-valve puff burst (bandpass noise through the pallet hole)
3. 3-band wooden harmonium body formant filter (warm box cavity ~290 Hz,
   classic nasal reed vowel ~880 Hz, brass presence edge ~2.25 kHz) + cabinet
   low-pass (~4.2-6.2 kHz depending on `timbre`).
4. Gentle bellows air breath and organic low-rate pressure swell.
5. Per-sample continuous phase accumulation & exponential pitch glide for
   artifact-free meend, kan swara, gamak, andolan, vibrato, and MIDI pitch-bend.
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


# 28 partials modeling an asymmetric brass free-reed wave (strong nasal mids + warm upper brass)
_NUM_HARMONICS = 28
_HARMONIC_ORDERS = np.arange(1, _NUM_HARMONICS + 1, dtype=np.float64)


def _build_reed_spectrum() -> np.ndarray:
    """Asymmetric free-reed partial amplitudes (subtle odd-harmonic brass tongue character)."""
    amps = np.empty(_NUM_HARMONICS, dtype=np.float64)
    for k in range(1, _NUM_HARMONICS + 1):
        # Free-reed rolloff ~ 1 / k^0.82 with slight odd-partial lift for hollow wood/brass timbre
        odd_lift = 1.18 if (k % 2 == 1) else 0.88
        # Slight dip around k=2 keeps the reed from sounding like a pure sawtooth/organ
        if k == 1:
            base = 1.00
        elif k == 2:
            base = 0.56
        elif k == 3:
            base = 0.68
        elif k == 4:
            base = 0.36
        else:
            base = (1.0 / (k ** 0.84)) * odd_lift
        amps[k - 1] = base
    return amps


_BASE_HARMONIC_AMPS = _build_reed_spectrum()


def _peaking_biquad(freq_hz: float, q: float, gain_db: float, sr: float) -> np.ndarray:
    """Compute a normalized RBJ peaking EQ SOS row `[b0, b1, b2, 1, a1, a2]`."""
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
    """Single polyphonic or continuous-pitch harmonium voice with reed speech transients."""

    def __init__(self, sample_rate: int, max_layers: int = 4) -> None:
        self.sr = float(sample_rate)
        self.active = False
        self.midi_note: Optional[int] = None
        self.is_continuous = False
        self.gate = False

        self.target_freq_hz = 240.0
        self.current_freq_hz = 240.0
        self.velocity = 0.0

        # ADSR & onset-transient state
        self.env = 0.0
        self.env_stage = "idle"  # idle, attack, decay, sustain, release
        self.age_samples = 0

        # Persistent oscillator phases per reed layer (rad)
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
        if was_idle or snap_pitch:
            self.current_freq_hz = self.target_freq_hz
        if self.env_stage in ("idle", "release"):
            self.env_stage = "attack"
            if was_idle:
                self.age_samples = 0

    def set_pitch(self, freq_hz: float, velocity: Optional[float] = None) -> None:
        self.target_freq_hz = max(30.0, min(freq_hz, self.sr * 0.40))
        if velocity is not None:
            self.velocity = max(0.0, min(1.0, velocity))

    def note_off(self) -> None:
        self.gate = False
        if self.env_stage != "idle":
            self.env_stage = "release"

    def kill(self) -> None:
        self.active = False
        self.gate = False
        self.env = 0.0
        self.env_stage = "idle"
        self.age_samples = 0
        self.midi_note = None


class HarmoniumEngine:
    """Real-time hybrid harmonium synthesizer (continuous pitch + MIDI polyphony)."""

    def __init__(
        self,
        sample_rate: int = 44100,
        register: str = "coupled_bm",
        volume: float = 0.60,
        timbre: float = 0.60,
        attack_ms: float = 18.0,
        decay_ms: float = 55.0,
        sustain_level: float = 0.90,
        release_ms: float = 105.0,
        pitch_glide_ms: float = 10.0,
        breath_noise_level: float = 0.018,
        key_click_level: float = 0.065,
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

        # ADSR & articulation
        self.attack_ms = float(max(2.0, attack_ms))
        self.decay_ms = float(max(5.0, decay_ms))
        self.sustain_level = float(np.clip(sustain_level, 0.1, 1.0))
        self.release_ms = float(max(8.0, release_ms))
        self.pitch_glide_ms = float(max(1.0, pitch_glide_ms))
        self.breath_noise_level = float(np.clip(breath_noise_level, 0.0, 0.15))
        self.key_click_level = float(np.clip(key_click_level, 0.0, 0.4))

        self._cont_voice = _HarmoniumVoice(sample_rate, max_layers=4)
        self._midi_voices = [_HarmoniumVoice(sample_rate, max_layers=4) for _ in range(max_polyphony)]
        self._rng = np.random.default_rng(seed)

        # Stateful wooden-body formant EQ & bellows-air bandpass
        self._body_sos = self._build_body_sos(self._timbre)
        self._body_zi = np.zeros((self._body_sos.shape[0], 2), dtype=np.float64)
        self._air_sos = butter(
            2,
            [420.0 / (0.5 * self._sr), 2400.0 / (0.5 * self._sr)],
            btype="band",
            output="sos",
        )
        self._air_zi = np.zeros((self._air_sos.shape[0], 2), dtype=np.float64)
        self._slow_lfo_phase = 0.0
        self._bellows_phase = 0.0

    def _build_body_sos(self, timbre: float) -> np.ndarray:
        """Build 3-band wooden harmonium formant filter + box low-pass."""
        # 1. Warm teak soundboard cavity resonance (~290 Hz)
        cavity = _peaking_biquad(290.0, q=1.4, gain_db=3.5 - 1.0 * timbre, sr=self._sr)
        # 2. Iconic nasal Indian harmonium reed vowel (~860-960 Hz)
        nasal = _peaking_biquad(860.0 + 120.0 * timbre, q=2.1, gain_db=2.5 + 4.0 * timbre, sr=self._sr)
        # 3. Brass reed edge / Calcutta projection (~2.1-2.5 kHz)
        edge = _peaking_biquad(2050.0 + 450.0 * timbre, q=1.9, gain_db=0.5 + 4.5 * timbre, sr=self._sr)
        # 4. Cabinet low-pass (removes digital hiss while keeping authentic brass buzz)
        lp_cutoff = 3400.0 + 2800.0 * timbre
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

    # ---- Continuous vocal-following API ----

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

    # ---- MIDI-like polyphonic control API ----

    def note_on(self, midi_note: int, velocity: float = 0.85) -> None:
        freq_hz = midi_to_hz(float(midi_note))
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
        """Advance ADSR smoothly sample-by-sample for click-free transitions."""
        env = np.empty(n, dtype=np.float64)
        # Slightly curved attack mimics reed inertia opening under bellows pressure
        atk_step = 1.0 / max(1.0, (self.attack_ms * 0.001) * self._sr)
        dec_step = (1.0 - self.sustain_level) / max(1.0, (self.decay_ms * 0.001) * self._sr)
        rel_coeff = math.exp(-1.0 / max(1.0, (self.release_ms * 0.001) * self._sr * 0.35))

        e = voice.env
        stage = voice.env_stage
        sus = self.sustain_level

        for i in range(n):
            if stage == "attack":
                e += atk_step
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
    ) -> np.ndarray:
        age0 = voice.age_samples
        env = self._compute_env_block(voice, n)
        voice.age_samples = age0 + n
        if not np.any(env > 0.0):
            return np.zeros(n, dtype=np.float64)

        # Smooth exponential per-sample pitch glide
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

        # Brass-reed onset pitch catch: starts ~10 cents flat and snaps into tune in ~16 ms
        t_age_s = (age0 + np.arange(n, dtype=np.float64)) / self._sr
        speech_cents = -10.0 * np.exp(-t_age_s / 0.011) if age0 < int(0.08 * self._sr) else 0.0
        freq_curve = freq_curve * (2.0 ** ((lfo_cents + speech_cents) / 1200.0))

        # Brighter tilt than an organ; `timbre` opens the brassy upper partials cleanly
        tilt_exp = 0.72 - timbre * 0.62
        base_tilt = _HARMONIC_ORDERS ** (-0.42 * tilt_exp)

        voice_out = np.zeros(n, dtype=np.float64)
        nyq_limit = 0.44 * self._sr
        layer_norm = max(1.0, sum(layer.gain for layer in reg.layers))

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
                * fade
            )
            active_idx = np.flatnonzero(amps > 1e-4)
            if active_idx.size == 0:
                continue

            sig = np.zeros(n, dtype=np.float64)
            for k in active_idx:
                sig += amps[k] * np.sin((k + 1) * phase_vec)
            voice_out += (layer.gain / layer_norm) * sig

        # Soft felt-padded wooden key thump + air puff on fresh key strike (first ~30 ms)
        onset_sig = np.zeros(n, dtype=np.float64)
        if self.key_click_level > 0.0 and age0 < int(0.035 * self._sr):
            soft_in = 1.0 - np.exp(-t_age_s / 0.0012)
            thump = soft_in * np.exp(-t_age_s / 0.005) * np.sin(2.0 * math.pi * 165.0 * t_age_s)
            puff = soft_in * np.exp(-t_age_s / 0.009) * self._rng.standard_normal(n) * 0.25
            onset_sig = (thump + puff) * (self.key_click_level * voice.velocity)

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

            # Subtle organic pitch drift + gentle bellows breathing amplitude swell
            t_idx = np.arange(num_frames, dtype=np.float64)
            lfo_dphi = 2.0 * math.pi * 0.22 / self._sr
            lfo_phase = self._slow_lfo_phase + t_idx * lfo_dphi
            self._slow_lfo_phase = float((self._slow_lfo_phase + num_frames * lfo_dphi) % (2.0 * math.pi))
            lfo_cents = 0.65 * np.sin(lfo_phase)

            bel_dphi = 2.0 * math.pi * 0.65 / self._sr
            bel_phase = self._bellows_phase + t_idx * bel_dphi
            self._bellows_phase = float((self._bellows_phase + num_frames * bel_dphi) % (2.0 * math.pi))
            bellows_env = bellows * (1.0 + 0.045 * np.sin(bel_phase))

            mix = np.zeros(num_frames, dtype=np.float64)
            total_env = 0.0
            for v in active_voices:
                mix += self._render_voice(v, num_frames, reg, timbre, bend_mult, lfo_cents)
                total_env = max(total_env, v.env * v.velocity)

            if len(active_voices) > 1:
                mix *= 1.0 / math.sqrt(min(len(active_voices), 4) * 0.65)

            # Subtle bellows air breath gated by active note energy
            if total_env > 1e-4 and self.breath_noise_level > 0.0:
                raw_noise = self._rng.standard_normal(num_frames)
                breath, self._air_zi = sosfilt(self._air_sos, raw_noise, zi=self._air_zi)
                mix += breath * (self.breath_noise_level * total_env * bellows)

            # Stateful 3-band wooden-body formant EQ
            body_out, self._body_zi = sosfilt(self._body_sos, mix * bellows_env, zi=self._body_zi)

            # Smooth volume ramp across block (no zipper noise)
            vol_curve = np.linspace(self._smoothed_volume, target_vol, num_frames, dtype=np.float64)
            self._smoothed_volume = target_vol

            # Warm brass-reed asymmetric saturation (even harmonic warmth like real reeds!)
            driven = body_out * 1.45
            shaped = (np.tanh(driven + 0.08 * (driven ** 2)) - np.tanh(0.08 * 0.0)) * vol_curve
            out = np.clip(shaped, -0.98, 0.98).astype(np.float32)
            self._last_peak = float(np.max(np.abs(out))) if out.size else 0.0
            return out
