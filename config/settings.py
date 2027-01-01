"""Typed configuration dataclasses with validation and YAML loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import yaml

DeviceRef = Optional[Union[int, str]]
DEFAULT_CONFIG_PATH = Path(__file__).with_name("default_config.yaml")


@dataclass
class AudioConfig:
    sample_rate: int = 44100
    block_size: int = 256
    dtype: str = "float32"
    ring_buffer_seconds: float = 2.0
    singer_device: DeviceRef = None
    tabla_device: DeviceRef = None
    singer_channel: int = 0
    tabla_channel: int = 1
    latency_hint: Union[str, float] = "low"

    def validate(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.dtype != "float32":
            raise ValueError(f"Only float32 audio dtype is supported in Phase 1, got {self.dtype!r}")
        if self.ring_buffer_seconds <= 0.1:
            raise ValueError(
                f"ring_buffer_seconds must be > 0.1, got {self.ring_buffer_seconds}"
            )
        if self.singer_channel < 0:
            raise ValueError(f"singer_channel must be >= 0, got {self.singer_channel}")
        if self.tabla_channel < 0:
            raise ValueError(f"tabla_channel must be >= 0, got {self.tabla_channel}")


@dataclass
class PitchConfig:
    algorithm: str = "yin"
    frame_size: int = 2048
    hop_size: int = 256
    fmin_hz: float = 65.0
    fmax_hz: float = 1100.0
    yin_threshold: float = 0.15
    silence_rms_threshold: float = 0.008
    min_confidence: float = 0.50
    remove_dc: bool = True

    def validate(self, sample_rate: int) -> None:
        if self.algorithm not in {"yin"}:
            raise ValueError(
                f"Unsupported pitch algorithm {self.algorithm!r} in Phase 1 (supported: 'yin')"
            )
        if self.frame_size < 128:
            raise ValueError(f"frame_size must be >= 128, got {self.frame_size}")
        if self.hop_size <= 0 or self.hop_size > self.frame_size:
            raise ValueError(
                f"hop_size must satisfy 0 < hop_size <= frame_size, "
                f"got hop_size={self.hop_size}, frame_size={self.frame_size}"
            )
        if not (0.0 < self.fmin_hz < self.fmax_hz < sample_rate / 2.0):
            raise ValueError(
                f"Require 0 < fmin_hz < fmax_hz < Nyquist ({sample_rate / 2.0:.1f} Hz), "
                f"got fmin={self.fmin_hz}, fmax={self.fmax_hz}"
            )
        max_lag = int(sample_rate / self.fmin_hz)
        if max_lag >= self.frame_size - 2:
            raise ValueError(
                f"frame_size ({self.frame_size}) is too small for fmin_hz={self.fmin_hz} Hz "
                f"at {sample_rate} Hz (need > {max_lag + 2} samples)"
            )
        if not (0.01 <= self.yin_threshold <= 0.99):
            raise ValueError(f"yin_threshold must be in [0.01, 0.99], got {self.yin_threshold}")
        if self.silence_rms_threshold < 0.0:
            raise ValueError(
                f"silence_rms_threshold must be >= 0, got {self.silence_rms_threshold}"
            )
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in [0, 1], got {self.min_confidence}")


@dataclass
class MusicConfig:
    tonic_hz: Optional[float] = None
    tuning: str = "just"
    tonic_min_hz: float = 80.0
    tonic_max_hz: float = 450.0
    history_seconds: float = 20.0
    min_voiced_frames: int = 20
    update_interval_frames: int = 12
    min_input_confidence: float = 0.65
    sigma_cents: float = 12.0
    pa_weight: float = 0.65
    ma_weight: float = 0.20
    stability_weighting: bool = True

    def validate(self) -> None:
        if self.tonic_hz is not None and not (20.0 < self.tonic_hz < 2000.0):
            raise ValueError(f"music.tonic_hz must be in (20, 2000), got {self.tonic_hz}")
        if self.tuning not in {"just", "equal"}:
            raise ValueError(f"music.tuning must be 'just' or 'equal', got {self.tuning!r}")
        if not (20.0 < self.tonic_min_hz < self.tonic_max_hz < 2000.0):
            raise ValueError(
                f"Invalid tonic bounds [{self.tonic_min_hz}, {self.tonic_max_hz}]"
            )
        if self.history_seconds <= 0.5:
            raise ValueError(f"music.history_seconds must be > 0.5, got {self.history_seconds}")
        if self.min_voiced_frames < 1:
            raise ValueError("music.min_voiced_frames must be >= 1")
        if self.update_interval_frames < 1:
            raise ValueError("music.update_interval_frames must be >= 1")
        if not (0.0 <= self.min_input_confidence <= 1.0):
            raise ValueError("music.min_input_confidence must be in [0, 1]")
        if self.sigma_cents <= 0.0:
            raise ValueError("music.sigma_cents must be > 0")
        if not (0.0 <= self.pa_weight <= 1.0) or not (0.0 <= self.ma_weight <= 1.0):
            raise ValueError("music.pa_weight and music.ma_weight must be in [0, 1]")
        if self.pa_weight >= 1.0:
            raise ValueError("music.pa_weight must be < 1.0 to avoid Sa/Pa inversion")


@dataclass
class TrajectoryConfig:
    history_seconds: float = 8.0
    min_cutoff_hz: float = 4.0
    beta: float = 0.015
    d_cutoff_hz: float = 12.0
    enable_despike: bool = True
    despike_threshold_cents: float = 250.0
    ornament_window_s: float = 1.6

    def validate(self) -> None:
        if self.history_seconds <= 0.5:
            raise ValueError("trajectory.history_seconds must be > 0.5")
        if self.min_cutoff_hz <= 0.0 or self.d_cutoff_hz <= 0.0:
            raise ValueError("trajectory cutoff frequencies must be > 0")
        if self.beta < 0.0:
            raise ValueError("trajectory.beta must be >= 0")
        if self.despike_threshold_cents <= 0.0:
            raise ValueError("trajectory.despike_threshold_cents must be > 0")
        if self.ornament_window_s < 0.4:
            raise ValueError("trajectory.ornament_window_s must be >= 0.4")


@dataclass
class HarmoniumConfig:
    enabled: bool = False
    mode: str = "hybrid"
    accompaniment_mode: str = "intelligent_accompaniment"
    enable_drone: bool = True
    output_device: DeviceRef = None
    sample_dir: Optional[str] = None
    register: str = "coupled_bm"
    volume: float = 0.55
    timbre: float = 0.62
    attack_ms: float = 24.0
    decay_ms: float = 65.0
    sustain_level: float = 0.90
    release_ms: float = 115.0
    pitch_glide_ms: float = 12.0
    breath_noise_level: float = 0.018
    hold_unvoiced_ms: float = 65.0

    def validate(self) -> None:
        if self.mode not in {"hybrid", "continuous", "keyboard"}:
            raise ValueError(
                f"harmonium.mode must be 'hybrid', 'continuous', or 'keyboard', got {self.mode!r}"
            )
        if self.accompaniment_mode not in {"melody_following", "intelligent_accompaniment", "real_keys"}:
            raise ValueError(
                "harmonium.accompaniment_mode must be 'melody_following', "
                f"'intelligent_accompaniment', or 'real_keys', got {self.accompaniment_mode!r}"
            )
        valid_regs = {"bass", "male", "female", "coupled_bm", "coupled_mf", "coupled_all"}
        if self.register not in valid_regs:
            raise ValueError(
                f"harmonium.register must be one of {sorted(valid_regs)}, got {self.register!r}"
            )
        if not (0.0 <= self.volume <= 1.0):
            raise ValueError("harmonium.volume must be in [0, 1]")
        if not (0.0 <= self.timbre <= 1.0):
            raise ValueError("harmonium.timbre must be in [0, 1]")
        if self.attack_ms < 1.0 or self.decay_ms < 1.0 or self.release_ms < 1.0:
            raise ValueError("harmonium ADSR times must be >= 1.0 ms")
        if not (0.1 <= self.sustain_level <= 1.0):
            raise ValueError("harmonium.sustain_level must be in [0.1, 1.0]")
        if self.pitch_glide_ms < 1.0:
            raise ValueError("harmonium.pitch_glide_ms must be >= 1.0")
        if not (0.0 <= self.breath_noise_level <= 0.15):
            raise ValueError("harmonium.breath_noise_level must be in [0, 0.15]")
        if self.hold_unvoiced_ms < 0.0:
            raise ValueError("harmonium.hold_unvoiced_ms must be >= 0")


@dataclass
class PhraseConfig:
    breath_max_s: float = 0.50
    phrase_end_min_s: float = 0.55
    handoff_resolved_s: float = 0.90
    handoff_unresolved_s: float = 1.65
    min_phrase_duration_s: float = 0.40
    resume_confirm_s: float = 0.04
    nyasa_velocity_max_c_s: float = 220.0

    def validate(self) -> None:
        if self.breath_max_s <= 0.05:
            raise ValueError("phrase.breath_max_s must be > 0.05")
        if self.phrase_end_min_s < self.breath_max_s:
            raise ValueError("phrase.phrase_end_min_s must be >= breath_max_s")
        if self.handoff_resolved_s < self.phrase_end_min_s:
            raise ValueError("phrase.handoff_resolved_s must be >= phrase_end_min_s")
        if self.handoff_unresolved_s < self.handoff_resolved_s:
            raise ValueError("phrase.handoff_unresolved_s must be >= handoff_resolved_s")
        if self.min_phrase_duration_s <= 0.0:
            raise ValueError("phrase.min_phrase_duration_s must be > 0")
        if self.resume_confirm_s < 0.0:
            raise ValueError("phrase.resume_confirm_s must be >= 0")


@dataclass
class RagaConfig:
    name: str = "yaman"
    max_notes: int = 8
    min_notes: int = 3
    seed: Optional[int] = None

    def validate(self) -> None:
        from raga.raga_definition import RAGAS

        if self.name not in RAGAS:
            raise ValueError(f"Unknown raga.name {self.name!r} (available: {len(RAGAS)} ragas)")
        if self.max_notes < 3 or self.min_notes < 2 or self.min_notes > self.max_notes:
            raise ValueError("Invalid raga min_notes/max_notes bounds")


@dataclass
class TaalConfig:
    name: str = "teentaal"
    initial_bpm: Optional[float] = None
    min_bpm: float = 45.0
    max_bpm: float = 220.0
    onset_multiplier: float = 2.4
    bass_ratio_threshold: float = 0.38

    def validate(self) -> None:
        from rhythm.taal import TAALS

        if self.name not in TAALS:
            raise ValueError(f"Unknown taal.name {self.name!r} (available: {len(TAALS)} taals)")
        if not (20.0 <= self.min_bpm < self.max_bpm <= 360.0):
            raise ValueError(f"Invalid taal BPM range [{self.min_bpm}, {self.max_bpm}]")
        if self.initial_bpm is not None and not (self.min_bpm <= self.initial_bpm <= self.max_bpm):
            raise ValueError("taal.initial_bpm must lie within [min_bpm, max_bpm]")
        if not (0.05 <= self.bass_ratio_threshold <= 0.95):
            raise ValueError("taal.bass_ratio_threshold must be in [0.05, 0.95]")


@dataclass
class MukhdaConfig:
    notation: Optional[str] = None
    profile_path: Optional[str] = None
    match_threshold: float = 0.68
    adapt_threshold: float = 0.80
    adapt_rate: float = 0.15
    reentry_confirm_s: float = 0.035

    def validate(self) -> None:
        if not (0.2 <= self.match_threshold <= 0.99):
            raise ValueError("mukhda.match_threshold must be in [0.2, 0.99]")
        if not (0.2 <= self.adapt_threshold <= 1.0):
            raise ValueError("mukhda.adapt_threshold must be in [0.2, 1.0]")
        if not (0.0 <= self.adapt_rate <= 0.5):
            raise ValueError("mukhda.adapt_rate must be in [0.0, 0.5]")
        if self.reentry_confirm_s < 0.0:
            raise ValueError("mukhda.reentry_confirm_s must be >= 0")


@dataclass
class TablaConfig:
    frame_size: int = 512
    clip_threshold: float = 0.98
    activity_db_above_floor: float = 9.0
    peak_hold_decay_db_per_s: float = 12.0

    def validate(self) -> None:
        if self.frame_size <= 0:
            raise ValueError(f"tabla.frame_size must be positive, got {self.frame_size}")
        if not (0.1 <= self.clip_threshold <= 1.0):
            raise ValueError(
                f"tabla.clip_threshold must be in [0.1, 1.0], got {self.clip_threshold}"
            )
        if self.activity_db_above_floor < 0.0:
            raise ValueError("tabla.activity_db_above_floor must be >= 0")


@dataclass
class MonitorConfig:
    refresh_hz: float = 15.0
    plain_log_interval_s: float = 0.1

    def validate(self) -> None:
        if self.refresh_hz <= 0:
            raise ValueError(f"monitor.refresh_hz must be positive, got {self.refresh_hz}")
        if self.plain_log_interval_s <= 0:
            raise ValueError("monitor.plain_log_interval_s must be positive")


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    pitch: PitchConfig = field(default_factory=PitchConfig)
    music: MusicConfig = field(default_factory=MusicConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    harmonium: HarmoniumConfig = field(default_factory=HarmoniumConfig)
    phrase: PhraseConfig = field(default_factory=PhraseConfig)
    raga: RagaConfig = field(default_factory=RagaConfig)
    taal: TaalConfig = field(default_factory=TaalConfig)
    mukhda: MukhdaConfig = field(default_factory=MukhdaConfig)
    tabla: TablaConfig = field(default_factory=TablaConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)

    def validate(self) -> None:
        self.audio.validate()
        self.pitch.validate(self.audio.sample_rate)
        self.music.validate()
        self.trajectory.validate()
        self.harmonium.validate()
        self.phrase.validate()
        self.raga.validate()
        self.taal.validate()
        self.mukhda.validate()
        self.tabla.validate()
        self.monitor.validate()


def _merge_dataclass(cls: type, data: Optional[dict[str, Any]]) -> Any:
    if not data:
        return cls()
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(data.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: Optional[Union[str, Path]] = None) -> AppConfig:
    """Load AppConfig from a YAML file (defaults to config/default_config.yaml)."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a mapping, got {type(raw).__name__}")
    allowed_sections = {"audio", "pitch", "music", "trajectory", "harmonium", "phrase", "raga", "taal", "mukhda", "tabla", "monitor"}
    unknown_sections = set(raw.keys()) - allowed_sections
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {sorted(unknown_sections)}")
    cfg = AppConfig(
        audio=_merge_dataclass(AudioConfig, raw.get("audio")),
        pitch=_merge_dataclass(PitchConfig, raw.get("pitch")),
        music=_merge_dataclass(MusicConfig, raw.get("music")),
        trajectory=_merge_dataclass(TrajectoryConfig, raw.get("trajectory")),
        harmonium=_merge_dataclass(HarmoniumConfig, raw.get("harmonium")),
        phrase=_merge_dataclass(PhraseConfig, raw.get("phrase")),
        raga=_merge_dataclass(RagaConfig, raw.get("raga")),
        taal=_merge_dataclass(TaalConfig, raw.get("taal")),
        mukhda=_merge_dataclass(MukhdaConfig, raw.get("mukhda")),
        tabla=_merge_dataclass(TablaConfig, raw.get("tabla")),
        monitor=_merge_dataclass(MonitorConfig, raw.get("monitor")),
    )
    cfg.validate()
    return cfg
