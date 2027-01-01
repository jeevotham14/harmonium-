"""Configurable settings for the multi-octave real-time vocal pitch engine.

Provides the recommended 48 kHz / 4096 / 512 multi-octave configuration alongside
lower-latency presets without modifying existing `config/settings.py` defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from config.settings import PitchConfig

PitchAlgorithm = Literal["yin", "autocorr", "crepe", "auto"]


@dataclass(frozen=True)
class AdvancedPitchSettings:
    """Complete tunable configuration for Phase 1 multi-octave pitch tracking."""

    algorithm: PitchAlgorithm = "yin"
    sample_rate: int = 48000
    frame_length: int = 4096
    hop_length: int = 512
    channels: int = 1
    fmin_hz: float = 65.0
    fmax_hz: float = 1000.0
    yin_threshold: float = 0.20
    rms_threshold: float = 0.003
    confidence_threshold: float = 0.65
    remove_dc: bool = True

    # Temporal filtering & outlier rejection
    median_window: int = 3
    outlier_jump_cents: float = 260.0
    min_cutoff_hz: float = 4.5
    beta: float = 0.020
    d_cutoff_hz: float = 12.0

    # Octave / harmonic confusion correction
    enable_octave_correction: bool = True
    harmonic_ratio_min: float = 0.18     # Min E(f0/2)/E(f0) to suspect a 2x harmonic lock
    octave_continuity_cents: float = 180.0

    # Optional neural TorchCREPE settings
    crepe_model: str = "tiny"            # 'tiny' (fast) or 'full' (accurate, larger download)
    crepe_device: str = "auto"           # 'auto' (CUDA if available else CPU), 'cuda', or 'cpu'
    crepe_batch_size: int = 1

    # Logging
    log_file: str = "logs/pitch_tracking.log"

    def to_pitch_config(self) -> PitchConfig:
        """Convert to existing `PitchConfig` so all legacy modules remain compatible."""
        return PitchConfig(
            algorithm="yin",
            frame_size=self.frame_length,
            hop_size=self.hop_length,
            fmin_hz=self.fmin_hz,
            fmax_hz=self.fmax_hz,
            yin_threshold=self.yin_threshold,
            silence_rms_threshold=self.rms_threshold,
            min_confidence=self.confidence_threshold,
            remove_dc=self.remove_dc,
        )


LOW_LATENCY_PRESET = AdvancedPitchSettings(
    algorithm="yin",
    sample_rate=44100,
    frame_length=2048,
    hop_length=256,
    fmin_hz=65.0,
    fmax_hz=1000.0,
    yin_threshold=0.18,
    rms_threshold=0.005,
    confidence_threshold=0.60,
)

HIGH_ACCURACY_48K_PRESET = AdvancedPitchSettings()
