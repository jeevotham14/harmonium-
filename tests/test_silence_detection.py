"""Tests for silence gating, noise rejection, invalid buffers, and voice recovery."""

from __future__ import annotations

import math

import numpy as np

from config.pitch_config import AdvancedPitchSettings
from pitch.pitch_detector import UnifiedPitchDetector

SR = 48000
FRAME_LEN = 4096
HOP_LEN = 512


def _make_detector(rms_threshold: float = 0.003) -> UnifiedPitchDetector:
    return UnifiedPitchDetector(
        AdvancedPitchSettings(
            algorithm="yin",
            sample_rate=SR,
            frame_length=FRAME_LEN,
            hop_length=HOP_LEN,
            rms_threshold=rms_threshold,
            confidence_threshold=0.65,
        )
    )


def test_digital_silence_rejected() -> None:
    det = _make_detector()
    silence = np.zeros(FRAME_LEN, dtype=np.float32)
    for idx in range(10):
        res = det.detect_result(silence, timestamp=idx * (HOP_LEN / SR))
        assert res.is_voiced is False
        assert res.frequency_hz == 0.0
        assert res.note == "---"
        assert res.midi_note == -1
        assert res.octave_saptak == "---"


def test_low_room_hum_below_rms_gate_rejected() -> None:
    det = _make_detector(rms_threshold=0.006)
    t = np.arange(FRAME_LEN, dtype=np.float64) / SR
    hum = (0.0025 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
    res = det.detect_result(hum, timestamp=0.0)
    assert res.is_voiced is False
    assert res.rms < 0.006


def test_loud_white_noise_rejected_by_confidence_gate() -> None:
    det = _make_detector()
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.12, size=FRAME_LEN).astype(np.float32)
    voiced_count = 0
    for idx in range(12):
        res = det.detect_result(noise, timestamp=idx * (HOP_LEN / SR))
        if res.is_voiced:
            voiced_count += 1
    assert voiced_count == 0, f"White noise falsely triggered {voiced_count}/12 frames"


def test_dc_offset_only_rejected() -> None:
    det = _make_detector()
    dc = np.full(FRAME_LEN, 0.25, dtype=np.float32)
    res = det.detect_result(dc, timestamp=0.0)
    assert res.is_voiced is False


def test_nan_and_inf_frames_safe() -> None:
    det = _make_detector()
    bad_nan = np.zeros(FRAME_LEN, dtype=np.float32)
    bad_nan[10] = float("nan")
    res_nan = det.detect_result(bad_nan, timestamp=0.0)
    assert res_nan.is_voiced is False

    bad_inf = np.zeros(FRAME_LEN, dtype=np.float32)
    bad_inf[20] = float("inf")
    res_inf = det.detect_result(bad_inf, timestamp=0.01)
    assert res_inf.is_voiced is False


def test_logging_writes_pitch_tracking_log(tmp_path) -> None:
    log_path = tmp_path / "pitch_tracking.log"
    det = UnifiedPitchDetector(
        AdvancedPitchSettings(
            algorithm="yin",
            sample_rate=SR,
            frame_length=FRAME_LEN,
            hop_length=HOP_LEN,
            log_file=str(log_path),
        ),
        enable_logging=True,
    )
    t = np.arange(FRAME_LEN, dtype=np.float64) / SR
    tone = (0.4 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    det.detect_result(np.zeros(FRAME_LEN, dtype=np.float32), timestamp=0.0)
    r = det.detect_result(tone, timestamp=0.02)
    # Flush handlers cleanly before inspecting file
    if det._logger is not None:
        for h in list(det._logger.handlers):
            h.flush()
            h.close()
            det._logger.removeHandler(h)
    assert r.is_voiced and abs(1200.0 * math.log2(r.frequency_hz / 261.63)) < 15.0
    text = log_path.read_text(encoding="utf-8")
    assert "SILENCE" in text
    assert "VOICED" in text
