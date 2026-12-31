"""FFT-accelerated YIN continuous fundamental frequency (F0) detector.

Implements De Cheveigné & Kawahara (2002) with:
- Exact FFT cross-correlation (mathematically equivalent to time-domain YIN, O(N log N))
- Cumulative mean normalized difference (CMND)
- Absolute-threshold local minimum selection to reduce octave errors
- Parabolic interpolation for sub-Hz continuous pitch accuracy
- Combined RMS energy + periodicity confidence gating
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from audio.level_meter import linear_to_dbfs
from config.settings import PitchConfig
from .base import PitchDetector, PitchEstimate


class YinPitchDetector(PitchDetector):
    """Low-latency continuous pitch estimator based on YIN."""

    def __init__(self, sample_rate: int, config: PitchConfig) -> None:
        config.validate(sample_rate)
        self.sample_rate = int(sample_rate)
        self.config = config
        self.frame_size = int(config.frame_size)

        self.tau_min = max(2, int(math.floor(self.sample_rate / config.fmax_hz)))
        self.tau_max = min(
            self.frame_size - 3,
            int(math.ceil(self.sample_rate / config.fmin_hz)),
        )
        if self.tau_max <= self.tau_min:
            raise ValueError(
                f"Invalid lag range [{self.tau_min}, {self.tau_max}] for "
                f"frame_size={self.frame_size}, sr={self.sample_rate}"
            )

        self.window_size = self.frame_size - self.tau_max
        self._n_fft = int(next_fast_len(self.frame_size + self.window_size))
        self._lag_indices = np.arange(1, self.tau_max + 1, dtype=np.float64)

        # Pre-allocate reusable scratch arrays for low GC overhead
        self._prefix_sq = np.empty(self.frame_size + 1, dtype=np.float64)
        self._prefix_sq[0] = 0.0

    def _compute_cmnd(self, x: np.ndarray) -> np.ndarray:
        """Compute exact YIN cumulative mean normalized difference for lags 0..tau_max."""
        w = self.window_size
        tau_max = self.tau_max

        # Prefix sums of squared signal for O(1) sliding window energy
        np.cumsum(x * x, out=self._prefix_sq[1:])
        e0 = self._prefix_sq[w]
        e_tau = self._prefix_sq[w : w + tau_max + 1] - self._prefix_sq[0 : tau_max + 1]

        # Exact cross-correlation R(tau) = sum_{j=0}^{W-1} x[j] * x[j + tau]
        spec_a = rfft(x[:w], n=self._n_fft)
        spec_b = rfft(x, n=self._n_fft)
        corr = irfft(spec_b * np.conj(spec_a), n=self._n_fft)[: tau_max + 1]

        diff = e0 + e_tau - 2.0 * corr
        np.maximum(diff, 0.0, out=diff)

        cmnd = np.empty(tau_max + 1, dtype=np.float64)
        cmnd[0] = 1.0
        running_sum = np.cumsum(diff[1:])
        # Safe division when signal is near-zero
        cmnd[1:] = np.where(
            running_sum > 1e-18,
            diff[1:] * self._lag_indices / np.maximum(running_sum, 1e-18),
            1.0,
        )
        return cmnd

    def _select_tau(self, cmnd: np.ndarray) -> int:
        """Pick the first CMND dip below threshold, or global minimum in [tau_min, tau_max]."""
        lo = self.tau_min
        hi = self.tau_max
        threshold = self.config.yin_threshold

        sub = cmnd[lo : hi + 1]
        below = np.flatnonzero(sub < threshold)
        if below.size > 0:
            tau = lo + int(below[0])
            while tau + 1 <= hi and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            return tau
        return lo + int(np.argmin(sub))

    @staticmethod
    def _parabolic_interp(cmnd: np.ndarray, tau: int, hi: int) -> tuple[float, float]:
        """Parabolically interpolate lag minimum for sub-sample accuracy."""
        y1 = float(cmnd[tau])
        if tau <= 1 or tau >= hi:
            return float(tau), float(np.clip(y1, 0.0, 1.0))

        y0 = float(cmnd[tau - 1])
        y2 = float(cmnd[tau + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) < 1e-12:
            return float(tau), float(np.clip(y1, 0.0, 1.0))

        delta = 0.5 * (y0 - y2) / denom
        delta = max(-0.5, min(0.5, delta))
        refined_y = y1 - 0.25 * (y0 - y2) * delta
        return float(tau) + delta, float(np.clip(refined_y, 0.0, 1.0))

    def detect(self, frame: np.ndarray, timestamp: float = 0.0) -> PitchEstimate:
        t0 = time.perf_counter()

        arr = np.asarray(frame, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self.frame_size:
            raise ValueError(
                f"Expected 1D frame of length {self.frame_size}, got shape {arr.shape}"
            )

        if not np.all(np.isfinite(arr)):
            dsp_ms = (time.perf_counter() - t0) * 1000.0
            return PitchEstimate(
                timestamp=timestamp,
                f0_hz=0.0,
                confidence=0.0,
                aperiodicity=1.0,
                voiced=False,
                rms=0.0,
                rms_dbfs=-120.0,
                dsp_time_ms=dsp_ms,
            )

        if self.config.remove_dc:
            x = arr - float(np.mean(arr))
        else:
            x = arr

        rms = float(np.sqrt(np.mean(x * x)))
        rms_dbfs = linear_to_dbfs(rms)

        # Energy gate first: skip FFT on silence to save CPU and avoid false hum pitches
        if rms < self.config.silence_rms_threshold:
            dsp_ms = (time.perf_counter() - t0) * 1000.0
            return PitchEstimate(
                timestamp=timestamp,
                f0_hz=0.0,
                confidence=0.0,
                aperiodicity=1.0,
                voiced=False,
                rms=rms,
                rms_dbfs=rms_dbfs,
                dsp_time_ms=dsp_ms,
            )

        cmnd = self._compute_cmnd(x)
        tau = self._select_tau(cmnd)
        refined_tau, aperiodicity = self._parabolic_interp(cmnd, tau, self.tau_max)

        f0_hz = self.sample_rate / refined_tau if refined_tau > 0.0 else 0.0
        confidence = float(np.clip(1.0 - aperiodicity, 0.0, 1.0))
        in_range = self.config.fmin_hz <= f0_hz <= self.config.fmax_hz
        voiced = in_range and (confidence >= self.config.min_confidence)

        dsp_ms = (time.perf_counter() - t0) * 1000.0
        return PitchEstimate(
            timestamp=timestamp,
            f0_hz=f0_hz if voiced else 0.0,
            confidence=confidence,
            aperiodicity=aperiodicity,
            voiced=voiced,
            rms=rms,
            rms_dbfs=rms_dbfs,
            dsp_time_ms=dsp_ms,
        )
