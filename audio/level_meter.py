"""Audio level metering (RMS, peak dBFS, clipping, noise floor, energy spikes)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EPSILON = 1e-12
MIN_DBFS = -120.0


def linear_to_dbfs(value: float) -> float:
    """Convert non-negative linear amplitude to dBFS (clamped at -120 dBFS)."""
    if value <= EPSILON:
        return MIN_DBFS
    return max(MIN_DBFS, 20.0 * math.log10(value))


@dataclass(frozen=True)
class LevelMetrics:
    rms: float
    rms_dbfs: float
    peak: float
    peak_dbfs: float
    peak_hold_dbfs: float
    noise_floor_dbfs: float
    snr_db: float
    clipped: bool
    clip_count: int
    is_active: bool
    energy_spike: bool


class LevelMeter:
    """Stateful input-level meter for independent mic monitoring."""

    def __init__(
        self,
        sample_rate: int,
        clip_threshold: float = 0.98,
        activity_db_above_floor: float = 9.0,
        peak_hold_decay_db_per_s: float = 12.0,
        spike_db_jump: float = 8.0,
        min_active_dbfs: float = -55.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.clip_threshold = float(clip_threshold)
        self.activity_db_above_floor = float(activity_db_above_floor)
        self.peak_hold_decay_db_per_s = float(peak_hold_decay_db_per_s)
        self.spike_db_jump = float(spike_db_jump)
        self.min_active_dbfs = float(min_active_dbfs)

        self._peak_hold_dbfs = MIN_DBFS
        self._noise_floor_dbfs = -65.0
        self._prev_rms_dbfs = MIN_DBFS
        self._clip_count = 0
        self._initialized = False

    def reset(self) -> None:
        self._peak_hold_dbfs = MIN_DBFS
        self._noise_floor_dbfs = -65.0
        self._prev_rms_dbfs = MIN_DBFS
        self._clip_count = 0
        self._initialized = False

    def process(self, samples: np.ndarray) -> LevelMetrics:
        if samples.size == 0:
            return LevelMetrics(
                rms=0.0,
                rms_dbfs=MIN_DBFS,
                peak=0.0,
                peak_dbfs=MIN_DBFS,
                peak_hold_dbfs=self._peak_hold_dbfs,
                noise_floor_dbfs=self._noise_floor_dbfs,
                snr_db=0.0,
                clipped=False,
                clip_count=self._clip_count,
                is_active=False,
                energy_spike=False,
            )

        arr = np.asarray(samples, dtype=np.float32)
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        peak = float(np.max(np.abs(arr)))
        rms_dbfs = linear_to_dbfs(rms)
        peak_dbfs = linear_to_dbfs(peak)

        clip_hits = int(np.count_nonzero(np.abs(arr) >= self.clip_threshold))
        clipped = clip_hits > 0
        if clipped:
            self._clip_count += clip_hits

        dt = arr.size / float(self.sample_rate)
        decayed = self._peak_hold_dbfs - self.peak_hold_decay_db_per_s * dt
        self._peak_hold_dbfs = max(peak_dbfs, decayed)

        is_first_frame = not self._initialized
        if is_first_frame:
            self._noise_floor_dbfs = min(rms_dbfs, -45.0)
            self._initialized = True
        else:
            # Drop quickly toward quieter floors, rise very slowly during sustained sound
            if rms_dbfs < self._noise_floor_dbfs:
                alpha = min(1.0, dt * 2.0)
                self._noise_floor_dbfs = (1.0 - alpha) * self._noise_floor_dbfs + alpha * rms_dbfs
            else:
                alpha = min(1.0, dt * 0.08)
                self._noise_floor_dbfs = (1.0 - alpha) * self._noise_floor_dbfs + alpha * min(
                    rms_dbfs, self._noise_floor_dbfs + 3.0
                )

        snr_db = max(0.0, rms_dbfs - self._noise_floor_dbfs)
        is_active = (rms_dbfs >= self.min_active_dbfs) and (snr_db >= self.activity_db_above_floor)

        # Diagnostic transient spike detector (NOT taal/onset ML — Phase 7 handles that).
        # Skip the first frame so startup audio cannot trigger a spurious jump from -120 dBFS.
        energy_spike = (
            (not is_first_frame)
            and is_active
            and (rms_dbfs - self._prev_rms_dbfs) >= self.spike_db_jump
        )
        self._prev_rms_dbfs = rms_dbfs

        return LevelMetrics(
            rms=rms,
            rms_dbfs=rms_dbfs,
            peak=peak,
            peak_dbfs=peak_dbfs,
            peak_hold_dbfs=self._peak_hold_dbfs,
            noise_floor_dbfs=self._noise_floor_dbfs,
            snr_db=snr_db,
            clipped=clipped,
            clip_count=self._clip_count,
            is_active=is_active,
            energy_spike=energy_spike,
        )
