"""Connects Phase 1-3 vocal pitch trajectories to HarmoniumEngine naturally.

Three explicit modes (eliminating blind 12-TET autotune snapping):
- `hybrid` (default): Preserves continuous vocal pitch trajectories (meend,
  andolan, gamak, kan swara) with smooth velocity-aware bellows dynamics — NO
  equal-tempered snapping and NO abrupt pitch jumps.
- `continuous`: Direct unquantized pitch tracking of `smoothed_f0_hz`.
- `keyboard`: Traditional fixed-reed discrete harmonium keys using **tonic-relative
  Just/Hindustani swara tuning** (never blind 12-TET when tonic is known), with
  boundary hysteresis and expressive phrase dynamics.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from music.swara import SwaraMapper
from pitch.trajectory import TrajectoryPoint
from .synth import HarmoniumEngine

FollowerMode = Literal["hybrid", "continuous", "keyboard"]


class HarmoniumFollower:
    """Drives HarmoniumEngine from vocal `TrajectoryPoint` updates with natural dynamics."""

    def __init__(
        self,
        engine: HarmoniumEngine,
        mode: FollowerMode = "hybrid",
        hold_unvoiced_s: float = 0.045,
        velocity: float = 0.82,
        min_confidence: float = 0.72,
        onset_confirm_frames: int = 4,
        key_hysteresis_cents: float = 30.0,
        min_note_hold_s: float = 0.085,
        self_echo_guard: bool = True,
        tuning: str = "just",
        tonic_hz: Optional[float] = None,
    ) -> None:
        if mode not in ("hybrid", "continuous", "keyboard"):
            raise ValueError(
                f"Unsupported follower mode {mode!r}; expected 'hybrid', 'continuous', or 'keyboard'."
            )
        self.engine = engine
        self.mode: FollowerMode = mode
        self.hold_unvoiced_s = float(max(0.0, hold_unvoiced_s))
        self.velocity = float(max(0.05, min(1.0, velocity)))
        self.min_confidence = float(min_confidence)
        self.onset_confirm_frames = int(max(1, onset_confirm_frames))
        self.key_hysteresis_cents = float(max(0.0, key_hysteresis_cents))
        self.min_note_hold_s = float(max(0.0, min_note_hold_s))
        self.self_echo_guard = bool(self_echo_guard)
        self.swara_mapper = SwaraMapper(tuning="equal" if tuning == "equal" else "just")
        self.tonic_hz = tonic_hz

        self._last_voiced_t: Optional[float] = None
        self._last_freq_hz: float = 0.0
        self._prev_freq_hz: Optional[float] = None
        self._active_key: Optional[int] = None
        self._active_key_since: float = 0.0
        self._voiced_streak: int = 0
        self._phrase_time_s: float = 0.0
        self._smoothed_vel: float = self.velocity * 0.85
        self._enabled = True

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def active_key(self) -> Optional[int]:
        return self._active_key

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self._release_all()

    def _release_all(self) -> None:
        if self._active_key is not None:
            self.engine.note_off(self._active_key)
            self._active_key = None
        self.engine.set_continuous_pitch(self._last_freq_hz or 240.0, gate=False)
        self._phrase_time_s = 0.0
        self._prev_freq_hz = None

    def reset(self) -> None:
        self._last_voiced_t = None
        self._last_freq_hz = 0.0
        self._prev_freq_hz = None
        self._active_key = None
        self._active_key_since = 0.0
        self._voiced_streak = 0
        self._phrase_time_s = 0.0
        self._smoothed_vel = self.velocity * 0.85
        self.engine.all_notes_off()

    def _is_likely_harmonic_echo(self, incoming_hz: float) -> bool:
        """Detect speaker-to-mic harmonic/octave bleed (0.5x, 2x, 3x of current sounding key)."""
        if not self.self_echo_guard or self._last_freq_hz <= 25.0:
            return False
        if self._active_key is None and self._prev_freq_hz is None:
            return False
        ratio = incoming_hz / self._last_freq_hz
        # Match 0.5x (octave drop), 2x (2nd harmonic), or 3x (3rd harmonic) within ~35 cents
        for target_r in (0.5, 2.0, 3.0):
            if abs(1200.0 * math.log2(ratio / target_r)) <= 35.0:
                return True
        return False

    def _expressive_velocity(self, point: TrajectoryPoint) -> float:
        """Compute natural, non-uniform phrase dynamics from confidence, pitch height, and motion."""
        base = self.velocity * (0.68 + 0.30 * min(1.0, max(0.0, point.confidence)))

        # Subtle natural swell as phrases ascend and taper gently when descending
        vel_slope = point.velocity_cents_per_s
        contour_boost = max(-0.10, min(0.12, vel_slope / 1600.0))

        # Slight bellows emphasis in upper-mid register, softer on deep kharaj
        ref_sa = point.sa_hz or self.tonic_hz
        reg_bias = 0.0
        if ref_sa and ref_sa > 0.0 and point.smoothed_f0_hz > 0.0:
            cents_above_sa = 1200.0 * math.log2(point.smoothed_f0_hz / ref_sa)
            reg_bias = max(-0.08, min(0.10, (cents_above_sa - 300.0) / 3600.0))

        # Gentle organic bellows breathing across sustained phrasing
        self._phrase_time_s += 0.0058
        breath = 0.045 * math.sin(2.0 * math.pi * 0.42 * self._phrase_time_s)

        target = max(0.28, min(0.98, base + contour_boost + reg_bias + breath))
        # Smooth velocity transitions so dynamics never stutter
        self._smoothed_vel = 0.82 * self._smoothed_vel + 0.18 * target
        return self._smoothed_vel

    def _select_tonic_key(self, freq_hz: float, sa_hz: Optional[float], timestamp_s: float) -> tuple[int, float]:
        """Map pitch to a discrete harmonium key using Hindustani tonic-relative tuning (not 12-TET!)."""
        if sa_hz is not None and sa_hz > 0.0:
            reading = self.swara_mapper.map_frequency(freq_hz, sa_hz)
            key_id = reading.saptak * 12 + reading.swara_index + 60
            target_hz = sa_hz * (2.0 ** (reading.saptak + reading.target_cents / 1200.0))
        else:
            midi_float = 69.0 + 12.0 * math.log2(max(freq_hz, 20.0) / 440.0)
            key_id = int(round(midi_float))
            target_hz = 440.0 * (2.0 ** ((key_id - 69.0) / 12.0))

        if self._active_key is None or key_id == self._active_key:
            return key_id, target_hz
        if (timestamp_s - self._active_key_since) < self.min_note_hold_s:
            return self._active_key, self._last_freq_hz

        # Hysteresis dead-zone prevents vibrato/andolan chatter across key boundaries
        dist_cents = abs(1200.0 * math.log2(max(freq_hz, 20.0) / max(target_hz, 20.0)))
        prev_dist = abs(1200.0 * math.log2(max(freq_hz, 20.0) / max(self._last_freq_hz, 20.0)))
        if prev_dist < (50.0 + self.key_hysteresis_cents) and dist_cents > 28.0:
            return self._active_key, self._last_freq_hz
        return key_id, target_hz

    def update(self, point: TrajectoryPoint) -> None:
        if not self._enabled:
            return

        if point.voiced and point.smoothed_f0_hz > 25.0 and point.confidence >= self.min_confidence:
            self._voiced_streak += 1
            # Debounce initial note onset: ignore 1-3 frame stray blips/noise/clicks
            if self._active_key is None and self._prev_freq_hz is None and self._voiced_streak < self.onset_confirm_frames:
                return

            # Suppress accidental octave/harmonic retriggering from speaker-to-mic bleed
            if (self._active_key is not None or self._prev_freq_hz is not None) and self._is_likely_harmonic_echo(point.smoothed_f0_hz):
                self._last_voiced_t = point.timestamp_s
                return

            self._last_voiced_t = point.timestamp_s
            vel = self._expressive_velocity(point)

            if self.mode in ("hybrid", "continuous"):
                # NEVER snap continuous vocal frequencies to equal-tempered notes!
                if self._active_key is not None:
                    self.engine.note_off(self._active_key)
                    self._active_key = None

                freq_hz = point.smoothed_f0_hz
                # In hybrid mode, gently guard against impossible single-frame leaps (> 900c in one hop)
                # while keeping genuine rapid kan, gamak, meend, and andolan 100% intact.
                if (
                    self.mode == "hybrid"
                    and self._prev_freq_hz is not None
                    and self._prev_freq_hz > 25.0
                ):
                    jump_cents = 1200.0 * math.log2(freq_hz / self._prev_freq_hz)
                    if abs(jump_cents) > 900.0:
                        freq_hz = self._prev_freq_hz * (2.0 ** (math.copysign(300.0, jump_cents) / 1200.0))

                self._prev_freq_hz = freq_hz
                self._last_freq_hz = freq_hz
                self.engine.set_continuous_pitch(freq_hz, gate=True, velocity=vel)
                return

            # Traditional fixed-reed mode (uses tonic-relative Just Intonation when Sa is known!)
            sa_hz = point.sa_hz or self.tonic_hz
            key_id, target_hz = self._select_tonic_key(point.smoothed_f0_hz, sa_hz, point.timestamp_s)
            if key_id != self._active_key:
                if self._active_key is not None:
                    self.engine.note_off(self._active_key)
                self.engine.note_on(key_id, velocity=vel, freq_hz_override=target_hz)
                self._active_key = key_id
                self._active_key_since = point.timestamp_s
                self._last_freq_hz = target_hz
            return

        # Hold briefly across micro-dropouts; otherwise release smoothly
        self._voiced_streak = 0
        still_holding = (
            self._last_voiced_t is not None
            and (point.timestamp_s - self._last_voiced_t) <= self.hold_unvoiced_s
            and self._last_freq_hz > 25.0
        )
        if not still_holding:
            self._release_all()
        elif self.mode in ("hybrid", "continuous"):
            self.engine.set_continuous_pitch(
                self._last_freq_hz,
                gate=True,
                velocity=self._smoothed_vel * 0.88,
            )
