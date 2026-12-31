"""Tests for LevelMeter and TablaInputMonitor."""

from __future__ import annotations

import numpy as np

from audio.level_meter import LevelMeter, linear_to_dbfs
from config.settings import TablaConfig
from rhythm.tabla_monitor import TablaInputMonitor


def test_linear_to_dbfs_values() -> None:
    assert abs(linear_to_dbfs(1.0) - 0.0) < 1e-6
    assert abs(linear_to_dbfs(0.5) - (-6.0206)) < 1e-2
    assert linear_to_dbfs(0.0) == -120.0


def test_clipping_and_peak_hold_decay() -> None:
    sr = 44100
    meter = LevelMeter(sr, clip_threshold=0.98, peak_hold_decay_db_per_s=20.0)

    loud = np.full(4410, 0.99, dtype=np.float32)
    m1 = meter.process(loud)
    assert m1.clipped is True
    assert m1.clip_count == 4410
    assert m1.peak_hold_dbfs > -0.2

    quiet = np.full(22050, 0.001, dtype=np.float32)  # 0.5 s later -> ~10 dB decay
    m2 = meter.process(quiet)
    assert m2.clipped is False
    assert m2.clip_count == 4410
    assert m2.peak_hold_dbfs < m1.peak_hold_dbfs - 8.0


def test_tabla_monitor_detects_percussive_spikes() -> None:
    sr = 44100
    cfg = TablaConfig(frame_size=512, activity_db_above_floor=9.0)
    monitor = TablaInputMonitor(sr, cfg)

    # Establish quiet room floor
    quiet = np.full(512 * 10, 0.0005, dtype=np.float32)
    snap = monitor.push_samples(quiet)
    assert snap is not None
    assert snap.spike_count == 0
    assert snap.level.is_active is False

    # Inject a percussive tabla-like burst
    t = np.arange(512 * 4, dtype=np.float64) / float(sr)
    burst = (0.5 * np.exp(-t * 45.0) * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
    snap = monitor.push_samples(burst)
    assert snap is not None
    assert snap.spike_count >= 1
    assert snap.frames_processed == 14


def test_first_loud_frame_does_not_false_spike() -> None:
    meter = LevelMeter(44100)
    loud_start = np.full(512, 0.25, dtype=np.float32)
    metrics = meter.process(loud_start)
    assert metrics.is_active is True
    assert metrics.energy_spike is False
