"""Phase 1: Independent tabla input-level monitoring.

NOTE: Taal, matra, Sam, Tali/Khali, and tempo tracking are intentionally NOT
implemented in Phase 1 (scheduled for Phase 7). This module strictly monitors
tabla microphone health, levels, clipping, noise floor, and diagnostic energy spikes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from audio.level_meter import LevelMeter, LevelMetrics
from config.settings import TablaConfig


@dataclass(frozen=True)
class TablaMonitorSnapshot:
    level: LevelMetrics
    spike_count: int
    frames_processed: int


class TablaInputMonitor:
    """Monitors tabla microphone level independently from vocal pitch tracking."""

    def __init__(self, sample_rate: int, config: TablaConfig) -> None:
        config.validate()
        self.sample_rate = int(sample_rate)
        self.config = config
        self.frame_size = int(config.frame_size)
        self._meter = LevelMeter(
            sample_rate=sample_rate,
            clip_threshold=config.clip_threshold,
            activity_db_above_floor=config.activity_db_above_floor,
            peak_hold_decay_db_per_s=config.peak_hold_decay_db_per_s,
        )
        self._pending = np.empty(0, dtype=np.float32)
        self._spike_count = 0
        self._frames_processed = 0
        self._latest: Optional[LevelMetrics] = None

    @property
    def latest(self) -> Optional[TablaMonitorSnapshot]:
        if self._latest is None:
            return None
        return TablaMonitorSnapshot(
            level=self._latest,
            spike_count=self._spike_count,
            frames_processed=self._frames_processed,
        )

    def reset(self) -> None:
        self._meter.reset()
        self._pending = np.empty(0, dtype=np.float32)
        self._spike_count = 0
        self._frames_processed = 0
        self._latest = None

    def push_samples(self, samples: np.ndarray) -> Optional[TablaMonitorSnapshot]:
        if samples.size == 0:
            return self.latest

        buf = (
            np.concatenate((self._pending, samples))
            if self._pending.size > 0
            else samples
        )
        offset = 0
        while offset + self.frame_size <= buf.shape[0]:
            frame = buf[offset : offset + self.frame_size]
            metrics = self._meter.process(frame)
            self._latest = metrics
            self._frames_processed += 1
            if metrics.energy_spike:
                self._spike_count += 1
            offset += self.frame_size

        self._pending = buf[offset:].copy() if offset < buf.shape[0] else np.empty(0, dtype=np.float32)
        return self.latest
