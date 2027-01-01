"""FFT-accelerated normalized autocorrelation pitch baseline for benchmarking vs YIN."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from audio.level_meter import linear_to_dbfs
from config.settings import PitchConfig
from .base import PitchDetector, PitchEstimate


class AutocorrPitchTracker(PitchDetector):
    """Normalized autocorrelation baseline pitch estimator implementing `PitchDetector`."""

    def __init__(self, sample_rate: int, config: PitchConfig) -> None:
        config.validate(sample_rate)
        self.sample_rate = int(sample_rate)
        self.config = config
        self.frame_size = int(config.frame_size)
        self.tau_min = max(2, int(math.floor(self.sample_rate / config.fmax_hz)))
        self.tau_max = min(self.frame_size - 3, int(math.ceil(self.sample_rate / config.fmin_hz)))
        self._window = np.hanning(self.frame_size).astype(np.float64)
        self._n_fft = int(next_fast_len(self.frame_size * 2))

    def detect(self, frame: np.ndarray, timestamp: float = 0.0) -> PitchEstimate:
        t0 = time.perf_counter()
        arr = np.asarray(frame, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self.frame_size:
            raise ValueError(f"Expected 1D frame of length {self.frame_size}, got {arr.shape}")

        if not np.all(np.isfinite(arr)):
            return PitchEstimate(timestamp, 0.0, 0.0, 1.0, False, 0.0, -120.0, (time.perf_counter() - t0) * 1000.0)

        x = (arr - float(np.mean(arr))) if self.config.remove_dc else arr
        rms = float(np.sqrt(np.mean(x * x)))
        rms_dbfs = linear_to_dbfs(rms)
        if rms < self.config.silence_rms_threshold:
            return PitchEstimate(timestamp, 0.0, 0.0, 1.0, False, rms, rms_dbfs, (time.perf_counter() - t0) * 1000.0)

        xw = x * self._window
        spec = rfft(xw, n=self._n_fft)
        ac = irfft(spec * np.conj(spec), n=self._n_fft)[: self.tau_max + 1]
        # Account for Hanning window taper via window autocorrelation
        win_ac = getattr(self, "_win_ac", None)
        if win_ac is None:
            ws = rfft(self._window, n=self._n_fft)
            win_ac = np.maximum(irfft(ws * np.conj(ws), n=self._n_fft)[: self.tau_max + 1], 1e-12)
            self._win_ac = win_ac
        ac0 = max(float(ac[0]), 1e-12)
        norm_ac = (ac / ac0) / (win_ac / max(float(win_ac[0]), 1e-12))

        sub = norm_ac[self.tau_min : self.tau_max + 1]
        # Pick the first strong peak above 0.85 * global peak to reduce subharmonic errors
        peak_val = float(np.max(sub))
        if peak_val <= 0.0:
            return PitchEstimate(timestamp, 0.0, 0.0, 1.0, False, rms, rms_dbfs, (time.perf_counter() - t0) * 1000.0)

        idx = int(np.argmax(sub))
        strong = np.flatnonzero(sub >= 0.90 * peak_val)
        if strong.size > 0:
            cand = self.tau_min + int(strong[0])
            while cand + 1 <= self.tau_max and norm_ac[cand + 1] > norm_ac[cand]:
                cand += 1
            tau = cand
        else:
            tau = self.tau_min + idx

        # Parabolic interpolation around peak
        if 1 < tau < self.tau_max:
            y0, y1, y2 = float(norm_ac[tau - 1]), float(norm_ac[tau]), float(norm_ac[tau + 1])
            denom = y0 - 2.0 * y1 + y2
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if abs(denom) > 1e-12 else 0.0
            ref_tau = float(tau) + delta
            conf = float(np.clip(y1 - 0.25 * (y0 - y2) * delta, 0.0, 1.0))
        else:
            ref_tau = float(tau)
            conf = float(np.clip(norm_ac[tau], 0.0, 1.0))

        f0_hz = self.sample_rate / ref_tau if ref_tau > 0.0 else 0.0
        in_range = self.config.fmin_hz <= f0_hz <= self.config.fmax_hz
        voiced = in_range and (conf >= self.config.min_confidence)
        return PitchEstimate(
            timestamp=timestamp,
            f0_hz=f0_hz if voiced else 0.0,
            confidence=conf,
            aperiodicity=float(1.0 - conf),
            voiced=voiced,
            rms=rms,
            rms_dbfs=rms_dbfs,
            dsp_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
