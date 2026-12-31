"""Connects Phase 1-3 vocal pitch tracking to HarmoniumEngine.

Supports two playing modes:
- `keyboard` (default, authentic harmonium): Maps vocal pitch to separate discrete
  harmonium keys (`note_on` / `note_off`) with boundary hysteresis so vibrato never
  chatters and brief kan swaras tap a separate key cleanly without sliding pitch.
- `continuous` (optional sarangi/synth-like): Drives continuous pitch modulation
  directly from `smoothed_f0_hz` for exact pitch-curve reproduction.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from pitch.trajectory import TrajectoryPoint
from .synth import HarmoniumEngine

FollowerMode = Literal["keyboard", "continuous"]


class HarmoniumFollower:
    """Drives HarmoniumEngine from vocal `TrajectoryPoint` updates."""

    def __init__(
        self,
        engine: HarmoniumEngine,
        mode: FollowerMode = "keyboard",
        hold_unvoiced_s: float = 0.055,
        velocity: float = 0.85,
        min_confidence: float = 0.50,
        key_hysteresis_cents: float = 22.0,
        min_note_hold_s: float = 0.032,
        tonic_hz: Optional[float] = None,
    ) -> None:
        if mode not in ("keyboard", "continuous"):
            raise ValueError(f"Unsupported follower mode {mode!r}; expected 'keyboard' or 'continuous'.")
        self.engine = engine
        self.mode: FollowerMode = mode
        self.hold_unvoiced_s = float(max(0.0, hold_unvoiced_s))
        self.velocity = float(max(0.05, min(1.0, velocity)))
        self.min_confidence = float(min_confidence)
        self.key_hysteresis_cents = float(max(0.0, key_hysteresis_cents))
        self.min_note_hold_s = float(max(0.0, min_note_hold_s))
        self.tonic_hz = tonic_hz

        self._last_voiced_t: Optional[float] = None
        self._last_freq_hz: float = 0.0
        self._active_key: Optional[int] = None
        self._active_key_since: float = 0.0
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

    def reset(self) -> None:
        self._last_voiced_t = None
        self._last_freq_hz = 0.0
        self._active_key = None
        self._active_key_since = 0.0
        self.engine.all_notes_off()

    def _select_key_with_hysteresis(self, freq_hz: float, timestamp_s: float) -> int:
        midi_float = 69.0 + 12.0 * math.log2(max(freq_hz, 20.0) / 440.0)
        nearest_key = int(round(midi_float))
        if self._active_key is None:
            return nearest_key
        if nearest_key == self._active_key:
            return self._active_key
        # Prevent micro-chatter right after pressing a key
        if (timestamp_s - self._active_key_since) < self.min_note_hold_s:
            return self._active_key
        # Hysteresis dead-zone so vibrato/andolan near a key midpoint doesn't flicker
        dist_cents = abs(midi_float - float(self._active_key)) * 100.0
        if dist_cents < (50.0 + self.key_hysteresis_cents):
            return self._active_key
        return nearest_key

    def update(self, point: TrajectoryPoint) -> None:
        if not self._enabled:
            return

        if point.voiced and point.smoothed_f0_hz > 25.0 and point.confidence >= self.min_confidence:
            self._last_voiced_t = point.timestamp_s
            self._last_freq_hz = point.smoothed_f0_hz
            vel = self.velocity * (0.78 + 0.22 * min(1.0, point.confidence))

            if self.mode == "continuous":
                if self._active_key is not None:
                    self.engine.note_off(self._active_key)
                    self._active_key = None
                self.engine.set_continuous_pitch(point.smoothed_f0_hz, gate=True, velocity=vel)
                return

            # Authentic discrete harmonium keyboard mode (no pitch bending!)
            key = self._select_key_with_hysteresis(point.smoothed_f0_hz, point.timestamp_s)
            if key != self._active_key:
                if self._active_key is not None:
                    self.engine.note_off(self._active_key)
                self.engine.note_on(key, velocity=vel)
                self._active_key = key
                self._active_key_since = point.timestamp_s
            return

        # Hold note briefly across micro-dropouts; otherwise release cleanly
        still_holding = (
            self._last_voiced_t is not None
            and (point.timestamp_s - self._last_voiced_t) <= self.hold_unvoiced_s
            and self._last_freq_hz > 25.0
        )
        if not still_holding:
            self._release_all()
        elif self.mode == "continuous":
            self.engine.set_continuous_pitch(self._last_freq_hz, gate=True, velocity=self.velocity * 0.8)
