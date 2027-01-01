"""Confidence-aware temporal pitch filter preserving fast transitions, vibrato & meend."""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

from .trajectory import OneEuroFilter


class PitchTemporalFilter:
    """Short median despike + outlier rejection + velocity-adaptive One-Euro smoothing."""

    def __init__(
        self,
        median_window: int = 3,
        outlier_jump_cents: float = 260.0,
        min_cutoff_hz: float = 4.5,
        beta: float = 0.020,
        d_cutoff_hz: float = 12.0,
        max_gap_s: float = 0.12,
    ) -> None:
        self.median_window = int(max(1, median_window))
        self.outlier_jump_cents = float(outlier_jump_cents)
        self.max_gap_s = float(max_gap_s)
        self._win: deque[float] = deque(maxlen=self.median_window)
        self._euro = OneEuroFilter(min_cutoff_hz=min_cutoff_hz, beta=beta, d_cutoff_hz=d_cutoff_hz)
        self._last_t: Optional[float] = None
        self._last_out_hz: float = 0.0
        self._pending_hz: Optional[float] = None
        self._pending_count: int = 0

    def reset(self) -> None:
        self._win.clear()
        self._euro.reset()
        self._last_t = None
        self._last_out_hz = 0.0
        self._pending_hz = None
        self._pending_count = 0

    def update(self, raw_hz: float, confidence: float, is_voiced: bool, timestamp_s: float) -> float:
        """Return stabilized F0 in Hz (0.0 if unvoiced). Never locks to a first pitch."""
        if self._last_t is not None and timestamp_s < self._last_t:
            self.reset()

        if not is_voiced or raw_hz <= 0.0:
            if self._last_t is not None and (timestamp_s - self._last_t) > self.max_gap_s:
                self.reset()
            return 0.0

        # Reset cleanly after silence so recovery onto a brand-new note is instantaneous!
        if self._last_t is not None and (timestamp_s - self._last_t) > self.max_gap_s:
            self.reset()

        hz = float(raw_hz)
        # Outlier rejection: require 2 consecutive frames to accept a huge single-frame leap
        # so isolated glitches drop out while real deliberate leaps confirm in just 1 extra hop!
        if self._last_out_hz > 0.0:
            jump_c = abs(1200.0 * math.log2(hz / self._last_out_hz))
            if jump_c > self.outlier_jump_cents and confidence < 0.90:
                if self._pending_hz is not None and abs(1200.0 * math.log2(hz / self._pending_hz)) < 120.0:
                    self._pending_count += 1
                else:
                    self._pending_hz = hz
                    self._pending_count = 1
                if self._pending_count < 2:
                    return self._last_out_hz
                # Confirmed deliberate jump! Reset filter straight to new note (zero lag!)
                self._win.clear()
                self._euro.reset()
                self._pending_hz = None
                self._pending_count = 0
            else:
                self._pending_hz = None
                self._pending_count = 0

        # Short causal median despike in log-frequency space
        log_hz = math.log2(hz)
        self._win.append(log_hz)
        sorted_w = sorted(self._win)
        med_log_hz = sorted_w[len(sorted_w) // 2]

        # Confidence-aware One-Euro smoothing (fast glides/meend automatically raise cutoff!)
        smooth_log_hz, _ = self._euro.filter(med_log_hz, timestamp_s)
        out_hz = 2.0 ** smooth_log_hz
        self._last_t = timestamp_s
        self._last_out_hz = out_hz
        return out_hz
