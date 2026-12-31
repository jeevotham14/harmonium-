"""Tests for the streaming VocalPitchPipeline and latency statistics."""

from __future__ import annotations

import time

import numpy as np

from config.settings import PitchConfig
from pitch.pipeline import VocalPitchPipeline


def test_streaming_pipeline_irregular_chunks_and_latency_stats() -> None:
    sr = 44100
    cfg = PitchConfig(frame_size=2048, hop_size=256)
    pipe = VocalPitchPipeline(sr, cfg)

    freq = 293.66  # Re (D4)
    total_samples = 2048 + 256 * 10
    t = np.arange(total_samples, dtype=np.float64) / float(sr)
    sig = (0.35 * np.sin(2.0 * np.pi * freq * t) + 0.15 * np.sin(4.0 * np.pi * freq * t)).astype(np.float32)

    all_estimates = []
    pos = 0
    chunk_sizes = [137, 256, 513, 64, 400]
    i = 0
    while pos < total_samples:
        sz = chunk_sizes[i % len(chunk_sizes)]
        chunk = sig[pos : pos + sz]
        all_estimates.extend(pipe.push_samples(chunk, capture_timestamp=time.perf_counter()))
        pos += sz
        i += 1

    # First estimate at sample 2048, then every 256 samples -> 11 estimates total
    assert len(all_estimates) == 11
    for est in all_estimates:
        assert est.voiced is True
        assert abs(1200.0 * np.log2(est.f0_hz / freq)) < 5.0

    stats = pipe.latency_stats()
    assert stats.frames_processed == 11
    assert stats.voiced_frames == 11
    assert stats.dsp_mean_ms > 0.0
    assert stats.dsp_p95_ms >= stats.dsp_mean_ms * 0.5
    assert stats.window_group_delay_ms > 20.0
