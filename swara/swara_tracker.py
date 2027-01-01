"""Temporal swara tracking with hysteresis and pitch stability analysis (Phase 2).

Key musical guarantees:
- Preserves exact continuous `frequency_hz`, `raw_frequency_hz`, and `deviation_cents`
  so meend, andolan, gamak, and shruti nuance are NEVER quantized away.
- Applies boundary hysteresis (`hysteresis_cents`) plus short confirmation
  (`switch_confirm_frames`) so vibrato or minor jitter near a midpoint does not
  rapidly flicker between two adjacent swaras.
- Genuine note transitions and glides confirm promptly (typically 2 frames ~ 20 ms).
- Silence and low-confidence inputs cleanly yield `SILENT` without fabricating swaras.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np

from pitch.pitch_result import PitchResult
from .swara_config import SwaraConfig
from .swara_mapper import HindustaniSwaraMapper, _circular_diff_cents
from .swara_result import PitchStability, SwaraDetectionResult, silent_swara_result


class SwaraTracker:
    """Real-time Hindustani swara tracker operating on continuous Phase 1 pitch output."""

    def __init__(
        self,
        sa_hz: float,
        config: Optional[SwaraConfig] = None,
        mapper: Optional[HindustaniSwaraMapper] = None,
    ) -> None:
        if sa_hz <= 0.0:
            raise ValueError(f"sa_hz must be positive, got {sa_hz}")
        self.config = config or SwaraConfig()
        self.sa_hz = float(sa_hz)
        self.mapper = mapper or HindustaniSwaraMapper(self.config)

        self._active_idx: Optional[int] = None
        self._pending_idx: Optional[int] = None
        self._pending_count: int = 0
        self._recent: deque[tuple[float, float]] = deque(maxlen=max(3, self.config.stability_window))
        self._last_t: Optional[float] = None
        self._last_result: Optional[SwaraDetectionResult] = None

    @property
    def last_result(self) -> Optional[SwaraDetectionResult]:
        return self._last_result

    def set_sa(self, sa_hz: float) -> None:
        """Update the active Sa tonic immediately and re-anchor swara tracking."""
        if sa_hz <= 0.0:
            raise ValueError(f"sa_hz must be positive, got {sa_hz}")
        self.sa_hz = float(sa_hz)
        self.reset()

    def reset(self) -> None:
        self._active_idx = None
        self._pending_idx = None
        self._pending_count = 0
        self._recent.clear()
        self._last_t = None
        self._last_result = None

    def _classify_stability(self) -> PitchStability:
        if len(self._recent) < 2:
            return "STABLE"
        ts = np.array([p[0] for p in self._recent], dtype=np.float64)
        cents = np.array([p[1] for p in self._recent], dtype=np.float64)
        dt = float(ts[-1] - ts[0])
        std_c = float(np.std(cents))
        # Net monotonic sweep rate detects meend / glides vs periodic vibrato
        if dt > 0.02:
            vel_c_s = abs(float(cents[-1] - cents[0]) / dt)
            if vel_c_s >= self.config.glide_vel_cents_per_s:
                return "GLIDING"
        if std_c <= self.config.stable_std_cents:
            return "STABLE"
        if std_c <= self.config.vibrato_std_cents:
            return "VIBRATO"
        return "UNSTABLE"

    def update(
        self,
        frequency_hz: float,
        confidence: float,
        is_voiced: bool,
        timestamp: float = 0.0,
        *,
        raw_frequency_hz: Optional[float] = None,
    ) -> SwaraDetectionResult:
        """Process one continuous pitch sample and return a `SwaraDetectionResult`."""
        if self._last_t is not None and timestamp < self._last_t:
            self.reset()

        if (not is_voiced) or frequency_hz <= 0.0 or confidence < self.config.min_confidence:
            self._active_idx = None
            self._pending_idx = None
            self._pending_count = 0
            self._recent.clear()
            self._last_t = timestamp
            res = silent_swara_result(
                sa_hz=self.sa_hz,
                timestamp=timestamp,
                tuning=self.config.tuning,
                confidence=confidence,
            )
            self._last_result = res
            return res

        cents_from_sa = 1200.0 * math.log2(frequency_hz / self.sa_hz)
        self._recent.append((float(timestamp), cents_from_sa))
        stability = self._classify_stability()

        raw_map = self.mapper.map_frequency(
            frequency_hz,
            self.sa_hz,
            raw_frequency_hz=raw_frequency_hz,
            confidence=confidence,
            timestamp=timestamp,
            pitch_stability=stability,
        )
        candidate_idx = raw_map.swara_index
        label_held = False

        if self._active_idx is None:
            self._active_idx = candidate_idx
            self._pending_idx = None
            self._pending_count = 0
        elif candidate_idx != self._active_idx:
            # Hysteresis check against currently active swara's ideal target
            active_target = self.mapper.target_cents[self._active_idx]
            cand_target = self.mapper.target_cents[candidate_idx]
            cents_in_oct = cents_from_sa % 1200.0
            dist_active = abs(_circular_diff_cents(cents_in_oct, active_target))
            dist_cand = abs(_circular_diff_cents(cents_in_oct, cand_target))
            # Switch immediately if clearly past the hysteresis margin, or confirm across consecutive frames
            if (dist_active - dist_cand) < self.config.hysteresis_cents:
                label_held = True
                self._pending_idx = None
                self._pending_count = 0
            else:
                if self._pending_idx == candidate_idx:
                    self._pending_count += 1
                else:
                    self._pending_idx = candidate_idx
                    self._pending_count = 1
                if self._pending_count >= self.config.switch_confirm_frames:
                    self._active_idx = candidate_idx
                    self._pending_idx = None
                    self._pending_count = 0
                else:
                    label_held = True
        else:
            self._pending_idx = None
            self._pending_count = 0

        self._last_t = timestamp
        if label_held and self._active_idx is not None:
            res = self.mapper.map_to_index(
                frequency_hz,
                self.sa_hz,
                self._active_idx,
                raw_frequency_hz=raw_frequency_hz,
                confidence=confidence,
                timestamp=timestamp,
                pitch_stability=stability,
                label_held=True,
            )
        else:
            res = raw_map
        self._last_result = res
        return res

    def update_from_pitch_result(self, pitch: PitchResult) -> SwaraDetectionResult:
        """Convenience bridge directly consuming Phase 1 `PitchResult`."""
        return self.update(
            frequency_hz=pitch.frequency_hz,
            confidence=pitch.confidence,
            is_voiced=pitch.is_voiced,
            timestamp=pitch.timestamp,
            raw_frequency_hz=pitch.raw_frequency_hz,
        )
