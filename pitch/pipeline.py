"""Real-time sliding-window vocal pitch pipeline with latency telemetry."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config.settings import PitchConfig
from .base import PitchDetector, PitchEstimate
from .yin_detector import YinPitchDetector


@dataclass(frozen=True)
class LatencyStats:
    frames_processed: int
    voiced_frames: int
    dsp_last_ms: float
    dsp_mean_ms: float
    dsp_p95_ms: float
    dsp_max_ms: float
    queue_wait_ms: float
    window_length_ms: float
    window_group_delay_ms: float


class VocalPitchPipeline:
    """Consumes variable-sized audio chunks and emits hop-aligned PitchEstimates."""

    def __init__(
        self,
        sample_rate: int,
        config: PitchConfig,
        detector: Optional[PitchDetector] = None,
        history_size: int = 512,
    ) -> None:
        config.validate(sample_rate)
        self.sample_rate = int(sample_rate)
        self.config = config
        self.frame_size = int(config.frame_size)
        self.hop_size = int(config.hop_size)
        self.detector = detector or YinPitchDetector(sample_rate, config)

        # Sliding ring window storing the most recent `frame_size` samples
        self._frame = np.zeros(self.frame_size, dtype=np.float32)
        self._samples_until_hop = self.frame_size
        self._frames_processed = 0
        self._voiced_frames = 0

        self._dsp_times_ms: deque[float] = deque(maxlen=history_size)
        self._dsp_sum_ms = 0.0
        self._dsp_max_ms = 0.0
        self._dsp_last_ms = 0.0
        self._queue_wait_ms = 0.0
        self._latest: Optional[PitchEstimate] = None

    @property
    def latest(self) -> Optional[PitchEstimate]:
        return self._latest

    @property
    def window_length_ms(self) -> float:
        return (self.frame_size / float(self.sample_rate)) * 1000.0

    @property
    def window_group_delay_ms(self) -> float:
        # Center-of-window delay for a causal sliding frame
        return 0.5 * self.window_length_ms

    def reset(self) -> None:
        self._frame.fill(0.0)
        self._samples_until_hop = self.frame_size
        self._frames_processed = 0
        self._voiced_frames = 0
        self._dsp_times_ms.clear()
        self._dsp_sum_ms = 0.0
        self._dsp_max_ms = 0.0
        self._dsp_last_ms = 0.0
        self._queue_wait_ms = 0.0
        self._latest = None

    def push_samples(
        self,
        samples: np.ndarray,
        capture_timestamp: float = 0.0,
    ) -> list[PitchEstimate]:
        """Feed new mono float32 samples; returns zero or more PitchEstimates."""
        if samples.size == 0:
            return []

        now = time.perf_counter()
        if capture_timestamp > 0.0:
            self._queue_wait_ms = max(0.0, (now - capture_timestamp) * 1000.0)

        results: list[PitchEstimate] = []
        idx = 0
        total = samples.shape[0]

        while idx < total:
            take = min(self._samples_until_hop, total - idx)
            chunk = samples[idx : idx + take]

            # Shift window left and append chunk
            if take >= self.frame_size:
                self._frame[:] = chunk[-self.frame_size :]
            else:
                self._frame[:-take] = self._frame[take:]
                self._frame[-take:] = chunk

            idx += take
            self._samples_until_hop -= take

            if self._samples_until_hop <= 0:
                self._samples_until_hop = self.hop_size
                est = self.detector.detect(self._frame, timestamp=capture_timestamp or now)
                self._latest = est
                self._frames_processed += 1
                if est.voiced:
                    self._voiced_frames += 1

                self._dsp_last_ms = est.dsp_time_ms
                self._dsp_sum_ms += est.dsp_time_ms
                if est.dsp_time_ms > self._dsp_max_ms:
                    self._dsp_max_ms = est.dsp_time_ms
                self._dsp_times_ms.append(est.dsp_time_ms)
                results.append(est)

        return results

    def latency_stats(self) -> LatencyStats:
        mean_ms = (
            self._dsp_sum_ms / self._frames_processed if self._frames_processed > 0 else 0.0
        )
        p95_ms = float(np.percentile(self._dsp_times_ms, 95)) if self._dsp_times_ms else 0.0
        return LatencyStats(
            frames_processed=self._frames_processed,
            voiced_frames=self._voiced_frames,
            dsp_last_ms=self._dsp_last_ms,
            dsp_mean_ms=mean_ms,
            dsp_p95_ms=p95_ms,
            dsp_max_ms=self._dsp_max_ms,
            queue_wait_ms=self._queue_wait_ms,
            window_length_ms=self.window_length_ms,
            window_group_delay_ms=self.window_group_delay_ms,
        )
