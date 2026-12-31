"""Continuous pitch trajectory smoothing, buffering, and ASCII visualization.

Key design principles for Hindustani classical vocals:
- NEVER discards raw pitch: every `TrajectoryPoint` keeps both raw and smoothed
  frequencies and continuous `cents_from_sa`.
- Uses a 3-point median despike filter (kills isolated 1-frame YIN octave errors
  without altering real ornaments >= 2 frames) followed by a velocity-adaptive
  One-Euro filter in cents space (smooths micro-jitter on sustained notes while
  tracking fast meend, kan swara, gamak, and taan movements with minimal lag).
- Never interpolates or smears across unvoiced silences.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

from music.swara import SwaraMapper, SwaraReading


def _alpha_from_cutoff(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-4))
    return 1.0 / (1.0 + tau / max(dt, 1e-5))


class OneEuroFilter:
    """Velocity-adaptive low-pass filter (Casiez et al., 2012) for continuous pitch."""

    def __init__(
        self,
        min_cutoff_hz: float = 4.0,
        beta: float = 0.015,
        d_cutoff_hz: float = 12.0,
    ) -> None:
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, timestamp_s: float) -> tuple[float, float]:
        """Return `(smoothed_value, smoothed_velocity_per_s)`."""
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev = timestamp_s
            return value, 0.0

        dt = timestamp_s - self._t_prev
        if dt <= 1e-5:
            return self._x_prev, self._dx_prev

        raw_dx = (value - self._x_prev) / dt
        a_d = _alpha_from_cutoff(self.d_cutoff_hz, dt)
        dx_hat = a_d * raw_dx + (1.0 - a_d) * self._dx_prev

        # Fast movement (meend, kan, gamak, taan) increases cutoff -> minimal lag & full peak height
        cutoff = self.min_cutoff_hz + self.beta * abs(dx_hat)
        a = _alpha_from_cutoff(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp_s
        return x_hat, dx_hat


@dataclass(frozen=True)
class TrajectoryPoint:
    """One continuous trajectory sample preserving both raw and smoothed pitch."""

    timestamp_s: float            # Sample-accurate monotonic time (seconds)
    voiced: bool
    confidence: float
    raw_f0_hz: float              # Original YIN F0 (0.0 if unvoiced)
    smoothed_f0_hz: float         # Ornament-preserving smoothed F0 (0.0 if unvoiced)
    sa_hz: Optional[float]        # Tonic used for cents conversion
    raw_cents_from_sa: Optional[float]
    smoothed_cents_from_sa: Optional[float]
    velocity_cents_per_s: float   # Instantaneous pitch slope (cents/s)
    swara: Optional[str]          # Compact nearest swara symbol (informational only)
    display_symbol: Optional[str] # With saptak marker (e.g., ".P", "G", "S'")
    deviation_cents: Optional[float]


class PitchTrajectoryBuffer:
    """Streaming despike + One-Euro trajectory buffer with ASCII contour renderer."""

    def __init__(
        self,
        history_seconds: float = 8.0,
        hop_seconds: float = 256 / 44100.0,
        min_cutoff_hz: float = 4.0,
        beta: float = 0.015,
        d_cutoff_hz: float = 12.0,
        enable_despike: bool = True,
        despike_threshold_cents: float = 250.0,
        max_unvoiced_gap_s: float = 0.08,
        swara_mapper: Optional[SwaraMapper] = None,
    ) -> None:
        self.history_seconds = float(history_seconds)
        self.hop_seconds = float(max(hop_seconds, 1e-4))
        self.enable_despike = bool(enable_despike)
        self.despike_threshold_cents = float(despike_threshold_cents)
        self.max_unvoiced_gap_s = float(max_unvoiced_gap_s)
        self.swara_mapper = swara_mapper or SwaraMapper(tuning="just")

        maxlen = max(32, int(math.ceil(self.history_seconds / self.hop_seconds)) + 16)
        self._points: deque[TrajectoryPoint] = deque(maxlen=maxlen)
        self._filter = OneEuroFilter(
            min_cutoff_hz=min_cutoff_hz,
            beta=beta,
            d_cutoff_hz=d_cutoff_hz,
        )
        # 3-sample causal sliding window for single-frame octave glitch suppression
        self._raw_cents_win: deque[float] = deque(maxlen=3)
        self._last_voiced_t: Optional[float] = None
        self._last_sa_hz: Optional[float] = None
        self._prev_smoothed_c: Optional[float] = None
        self._frame_count = 0

    @property
    def points(self) -> list[TrajectoryPoint]:
        return list(self._points)

    def reset(self) -> None:
        self._points.clear()
        self._filter.reset()
        self._raw_cents_win.clear()
        self._last_voiced_t = None
        self._last_sa_hz = None
        self._prev_smoothed_c = None
        self._frame_count = 0

    def _median_despike(self, val: float) -> float:
        """Replace isolated 1-frame pitch spikes while keeping >= 2-frame ornaments intact."""
        if not self.enable_despike:
            return val
        self._raw_cents_win.append(val)
        if len(self._raw_cents_win) < 3:
            return val
        a, b, c = self._raw_cents_win[0], self._raw_cents_win[1], self._raw_cents_win[2]
        med = sorted((a, b, c))[1]
        # Only suppress if the newest value jumped wildly relative to BOTH neighbors
        if abs(c - a) > self.despike_threshold_cents and abs(c - b) > self.despike_threshold_cents:
            # Replace with recent stable median only for the outlier spike
            return med
        return val

    def push(
        self,
        f0_hz: float,
        confidence: float,
        voiced: bool,
        sa_hz: Optional[float],
        timestamp_s: Optional[float] = None,
    ) -> TrajectoryPoint:
        """Append one pitch frame and return the resulting `TrajectoryPoint`."""
        ts = (
            float(timestamp_s)
            if timestamp_s is not None
            else self._frame_count * self.hop_seconds
        )
        self._frame_count += 1

        if not voiced or f0_hz <= 0.0:
            if (
                self._last_voiced_t is not None
                and (ts - self._last_voiced_t) > self.max_unvoiced_gap_s
            ):
                self._filter.reset()
                self._raw_cents_win.clear()
                self._prev_smoothed_c = None
            pt = TrajectoryPoint(
                timestamp_s=ts,
                voiced=False,
                confidence=float(confidence),
                raw_f0_hz=0.0,
                smoothed_f0_hz=0.0,
                sa_hz=sa_hz,
                raw_cents_from_sa=None,
                smoothed_cents_from_sa=None,
                velocity_cents_per_s=0.0,
                swara=None,
                display_symbol=None,
                deviation_cents=None,
            )
            self._points.append(pt)
            return pt

        # Reference tonic (falls back to 220 Hz purely for internal continuity while calibrating)
        ref_sa = sa_hz if (sa_hz is not None and sa_hz > 0.0) else None
        if ref_sa is not None and self._last_sa_hz is not None:
            # If tonic shifted by > 5 cents, reset filter so we don't invent a fake glide
            if abs(1200.0 * math.log2(ref_sa / self._last_sa_hz)) > 5.0:
                self._filter.reset()
                self._raw_cents_win.clear()
                self._prev_smoothed_c = None
        if ref_sa is not None:
            self._last_sa_hz = ref_sa

        # Convert to continuous cents relative to Sa (or fixed 220 Hz before Sa locks)
        base_hz = ref_sa if ref_sa is not None else 220.0
        raw_c = 1200.0 * math.log2(f0_hz / base_hz)

        # Reset filter after a real unvoiced break
        if (
            self._last_voiced_t is not None
            and (ts - self._last_voiced_t) > self.max_unvoiced_gap_s
        ):
            self._filter.reset()
            self._raw_cents_win.clear()
            self._prev_smoothed_c = None

        despiked_c = self._median_despike(raw_c)
        smooth_c, vel_c_per_s = self._filter.filter(despiked_c, ts)
        smoothed_hz = base_hz * (2.0 ** (smooth_c / 1200.0))

        self._last_voiced_t = ts
        self._prev_smoothed_c = smooth_c

        reading: Optional[SwaraReading] = None
        if ref_sa is not None:
            reading = self.swara_mapper.map_frequency(smoothed_hz, ref_sa)

        pt = TrajectoryPoint(
            timestamp_s=ts,
            voiced=True,
            confidence=float(confidence),
            raw_f0_hz=float(f0_hz),
            smoothed_f0_hz=float(smoothed_hz),
            sa_hz=ref_sa,
            raw_cents_from_sa=raw_c if ref_sa is not None else None,
            smoothed_cents_from_sa=smooth_c if ref_sa is not None else None,
            velocity_cents_per_s=float(vel_c_per_s),
            swara=reading.swara if reading else None,
            display_symbol=reading.display_symbol if reading else None,
            deviation_cents=reading.deviation_cents if reading else None,
        )
        self._points.append(pt)
        return pt

    def recent_points(self, duration_s: float) -> list[TrajectoryPoint]:
        if not self._points:
            return []
        cutoff = self._points[-1].timestamp_s - duration_s
        return [p for p in self._points if p.timestamp_s >= cutoff]

    def render_ascii_trajectory(
        self,
        duration_s: float = 2.5,
        width: int = 56,
        height: int = 7,
    ) -> str:
        """Render a compact multi-row ASCII continuous pitch contour for terminal UI."""
        pts = self.recent_points(duration_s)
        voiced_pts = [
            p for p in pts if p.voiced and p.smoothed_cents_from_sa is not None
        ]
        if not voiced_pts:
            return "  (no voiced pitch contour in recent window)"

        t_end = pts[-1].timestamp_s
        t_start = max(0.0, t_end - duration_s)
        span_t = max(duration_s, 1e-4)

        vals = [p.smoothed_cents_from_sa for p in voiced_pts if p.smoothed_cents_from_sa is not None]
        lo = min(vals)
        hi = max(vals)
        pad = max(60.0, (hi - lo) * 0.15)
        y_min = math.floor((lo - pad) / 50.0) * 50.0
        y_max = math.ceil((hi + pad) / 50.0) * 50.0
        if y_max - y_min < 200.0:
            mid = 0.5 * (y_min + y_max)
            y_min = mid - 100.0
            y_max = mid + 100.0

        grid = [[" "] * width for _ in range(height)]
        # Draw subtle baseline grid row for Sa (0 cents) if visible
        if y_min <= 0.0 <= y_max:
            sa_row = int(round((y_max - 0.0) / (y_max - y_min) * (height - 1)))
            sa_row = max(0, min(height - 1, sa_row))
            for col in range(width):
                grid[sa_row][col] = "-"

        for p in voiced_pts:
            c = p.smoothed_cents_from_sa
            assert c is not None
            col = int(round((p.timestamp_s - t_start) / span_t * (width - 1)))
            row = int(round((y_max - c) / (y_max - y_min) * (height - 1)))
            if 0 <= col < width and 0 <= row < height:
                grid[row][col] = "*"

        lines: list[str] = []
        for r in range(height):
            label = ""
            if r == 0:
                label = f"{y_max:+5.0f}c "
            elif r == height - 1:
                label = f"{y_min:+5.0f}c "
            elif r == height // 2:
                label = f"{0.5 * (y_min + y_max):+5.0f}c "
            else:
                label = "       "
            lines.append(label + "|" + "".join(grid[r]) + "|")
        return "\n".join(lines)
