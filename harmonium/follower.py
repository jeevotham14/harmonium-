"""Connects Phase 1-3 continuous vocal pitch trajectories to HarmoniumEngine."""

from __future__ import annotations

from typing import Optional

from pitch.trajectory import TrajectoryPoint
from .synth import HarmoniumEngine


class HarmoniumFollower:
    """Drives HarmoniumEngine continuously from vocal `TrajectoryPoint` updates.

    Includes short unvoiced release hysteresis so brief consonant or glottal
    dropouts do not cause choppy re-attacks.
    """

    def __init__(
        self,
        engine: HarmoniumEngine,
        hold_unvoiced_s: float = 0.055,
        velocity: float = 0.85,
        min_confidence: float = 0.50,
    ) -> None:
        self.engine = engine
        self.hold_unvoiced_s = float(max(0.0, hold_unvoiced_s))
        self.velocity = float(max(0.05, min(1.0, velocity)))
        self.min_confidence = float(min_confidence)
        self._last_voiced_t: Optional[float] = None
        self._last_freq_hz: float = 0.0
        self._enabled = True

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self.engine.set_continuous_pitch(self._last_freq_hz or 240.0, gate=False)

    def reset(self) -> None:
        self._last_voiced_t = None
        self._last_freq_hz = 0.0
        self.engine.all_notes_off()

    def update(self, point: TrajectoryPoint) -> None:
        if not self._enabled:
            return

        if point.voiced and point.smoothed_f0_hz > 25.0 and point.confidence >= self.min_confidence:
            self._last_voiced_t = point.timestamp_s
            self._last_freq_hz = point.smoothed_f0_hz
            # Slight dynamic expression from pitch confidence
            vel = self.velocity * (0.75 + 0.25 * min(1.0, point.confidence))
            self.engine.set_continuous_pitch(point.smoothed_f0_hz, gate=True, velocity=vel)
            return

        # Hold note briefly across micro-dropouts; otherwise trigger smooth ADSR release
        if (
            self._last_voiced_t is not None
            and (point.timestamp_s - self._last_voiced_t) <= self.hold_unvoiced_s
            and self._last_freq_hz > 25.0
        ):
            self.engine.set_continuous_pitch(self._last_freq_hz, gate=True, velocity=self.velocity * 0.8)
        else:
            self.engine.set_continuous_pitch(self._last_freq_hz or 240.0, gate=False)
