"""Tests for configuration validation and dual-capture topology planning."""

from __future__ import annotations

import pytest

from audio.capture import DualAudioCapture
from audio.devices import AudioDeviceInfo
from config.settings import AudioConfig, PitchConfig, load_config


def test_default_config_loads_and_validates() -> None:
    cfg = load_config()
    cfg.validate()
    assert cfg.audio.sample_rate in (44100, 48000)
    assert cfg.pitch.algorithm == "yin"


def test_invalid_pitch_frame_size_rejected() -> None:
    cfg = PitchConfig(frame_size=256, hop_size=128, fmin_hz=65.0)
    with pytest.raises(ValueError):
        cfg.validate(44100)


def _fake_dev(idx: int, name: str, ch: int, default_in: bool = False) -> AudioDeviceInfo:
    return AudioDeviceInfo(
        index=idx,
        name=name,
        hostapi="TestAPI",
        max_input_channels=ch,
        max_output_channels=0,
        default_samplerate=44100.0,
        is_default_input=default_in,
        is_default_output=False,
    )


def test_topology_shared_stereo_device(monkeypatch) -> None:
    stereo = _fake_dev(0, "Stereo Array", 2, default_in=True)
    monkeypatch.setattr("audio.capture.resolve_input_device", lambda ref: stereo)

    cap = DualAudioCapture(AudioConfig(singer_channel=0, tabla_channel=1))
    mode, s_dev, t_dev, s_ch, t_ch = cap.plan_topology()
    assert mode == "shared"
    assert s_dev.index == 0 and t_dev is not None and t_dev.index == 0
    assert (s_ch, t_ch) == (0, 1)


def test_topology_separate_mono_mics_auto_channel(monkeypatch) -> None:
    mic1 = _fake_dev(1, "Vocal USB Mic", 1)
    mic2 = _fake_dev(2, "Tabla USB Mic", 1)

    def _resolve(ref):
        return mic1 if ref == 1 else mic2

    monkeypatch.setattr("audio.capture.resolve_input_device", _resolve)
    cap = DualAudioCapture(AudioConfig(singer_device=1, tabla_device=2, singer_channel=0, tabla_channel=1))
    mode, s_dev, t_dev, s_ch, t_ch = cap.plan_topology()
    assert mode == "separate"
    assert s_dev.index == 1 and t_dev is not None and t_dev.index == 2
    assert (s_ch, t_ch) == (0, 0)


def test_topology_rejects_same_mono_device_for_both(monkeypatch) -> None:
    mono = _fake_dev(0, "Mono Mic", 1, default_in=True)
    monkeypatch.setattr("audio.capture.resolve_input_device", lambda ref: mono)

    cap = DualAudioCapture(AudioConfig(singer_channel=0, tabla_channel=0))
    with pytest.raises(ValueError, match="single-channel"):
        cap.plan_topology()


def test_topology_singer_only_allows_mono(monkeypatch) -> None:
    mono = _fake_dev(0, "Mono Mic", 1, default_in=True)
    monkeypatch.setattr("audio.capture.resolve_input_device", lambda ref: mono)

    cap = DualAudioCapture(AudioConfig(singer_channel=0), singer_only=True)
    mode, s_dev, t_dev, s_ch, t_ch = cap.plan_topology()
    assert mode == "singer_only"
    assert s_dev.index == 0 and t_dev is None
    assert s_ch == 0 and t_ch == -1
