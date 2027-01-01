"""Unified multi-octave vocal pitch detector wrapping YIN, Autocorrelation, and CREPE.

Combines:
- Swappable backend (`yin` default, `autocorr` baseline, optional `crepe` via TorchCREPE)
- Evidence-based `OctaveCorrector` (fixes 0.5x / 2x / 3x harmonic confusion)
- `PitchTemporalFilter` (short median + outlier rejection + One-Euro smoothing)
- Structured `PitchResult` output (never locked to a fixed tonic or note)
- Optional rotating file logging (`logs/pitch_tracking.log`)
"""

from __future__ import annotations

import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

import numpy as np

from config.pitch_config import AdvancedPitchSettings, LOW_LATENCY_PRESET
from .autocorr_tracker import AutocorrPitchTracker
from .base import PitchDetector, PitchEstimate
from .crepe_tracker import CrepePitchTracker
from .octave_corrector import OctaveCorrector
from .pitch_filter import PitchTemporalFilter
from .pitch_result import PitchResult, build_pitch_result
from .yin_detector import YinPitchDetector


def _setup_pitch_logger(log_path: Optional[str]) -> Optional[logging.Logger]:
    if not log_path:
        return None
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pitch_tracking")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = RotatingFileHandler(str(path), maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
        logger.addHandler(fh)
        logger.propagate = False
    return logger


class UnifiedPitchDetector(PitchDetector):
    """Unified multi-octave continuous F0 tracker compatible with `VocalPitchPipeline`."""

    def __init__(
        self,
        settings: Optional[AdvancedPitchSettings] = None,
        sa_hz: Optional[float] = None,
        enable_logging: bool = False,
    ) -> None:
        self.settings = settings or LOW_LATENCY_PRESET
        self.sa_hz = sa_hz
        p_cfg = self.settings.to_pitch_config()
        sr = self.settings.sample_rate

        algo = self.settings.algorithm
        if algo == "autocorr":
            self.backend: PitchDetector = AutocorrPitchTracker(sr, p_cfg)
            self.active_algorithm = "autocorr"
        elif algo in ("crepe", "auto"):
            crepe = CrepePitchTracker(
                sr,
                p_cfg,
                model_capacity=self.settings.crepe_model,
                device=self.settings.crepe_device,
                batch_size=self.settings.crepe_batch_size,
            )
            if crepe.available:
                self.backend = crepe
                self.active_algorithm = f"crepe:{crepe.device}"
            elif algo == "auto":
                self.backend = YinPitchDetector(sr, p_cfg)
                self.active_algorithm = "yin"
            else:
                self.backend = crepe  # Gracefully falls back internally to YIN
                self.active_algorithm = "yin(crepe-unavailable)"
        else:
            self.backend = YinPitchDetector(sr, p_cfg)
            self.active_algorithm = "yin"

        self.octave_corrector = (
            OctaveCorrector(
                sample_rate=sr,
                fmin_hz=self.settings.fmin_hz,
                fmax_hz=self.settings.fmax_hz,
                harmonic_ratio_min=self.settings.harmonic_ratio_min,
                continuity_cents=self.settings.octave_continuity_cents,
            )
            if self.settings.enable_octave_correction
            else None
        )
        self.temporal_filter = PitchTemporalFilter(
            median_window=self.settings.median_window,
            outlier_jump_cents=self.settings.outlier_jump_cents,
            min_cutoff_hz=self.settings.min_cutoff_hz,
            beta=self.settings.beta,
            d_cutoff_hz=self.settings.d_cutoff_hz,
        )
        self._logger = _setup_pitch_logger(self.settings.log_file if enable_logging else None)
        self._last_result: Optional[PitchResult] = None

    @property
    def last_result(self) -> Optional[PitchResult]:
        return self._last_result

    def reset(self) -> None:
        if self.octave_corrector is not None:
            self.octave_corrector.reset()
        self.temporal_filter.reset()
        self._last_result = None

    def detect_result(self, frame: np.ndarray, timestamp: float = 0.0) -> PitchResult:
        """Analyze one mono frame and return a rich, stabilized `PitchResult`."""
        t0 = time.perf_counter()
        est = self.backend.detect(frame, timestamp=timestamp)
        raw_hz = est.f0_hz if est.voiced else 0.0
        corrected_hz = raw_hz
        was_corrected = False

        if est.voiced and raw_hz > 0.0 and self.octave_corrector is not None:
            corrected_hz, was_corrected = self.octave_corrector.correct(
                raw_hz, est.confidence, frame=frame
            )

        stable_hz = self.temporal_filter.update(
            corrected_hz, est.confidence, est.voiced, timestamp_s=timestamp
        )
        is_voiced = bool(est.voiced and stable_hz > 0.0)
        total_ms = (time.perf_counter() - t0) * 1000.0

        res = build_pitch_result(
            frequency_hz=stable_hz,
            raw_frequency_hz=raw_hz,
            confidence=est.confidence,
            rms=est.rms,
            rms_dbfs=est.rms_dbfs,
            is_voiced=is_voiced,
            timestamp=timestamp,
            algorithm=self.active_algorithm,
            sa_hz=self.sa_hz,
            octave_corrected=was_corrected,
            dsp_time_ms=total_ms,
        )
        self._last_result = res
        if self._logger is not None:
            if res.is_voiced:
                self._logger.info(
                    "VOICED note=%s f0=%.2fHz raw=%.2fHz conf=%.3f rms=%.4f cents=%+.1f saptak=%s algo=%s corr=%s %.2fms",
                    res.note, res.frequency_hz, res.raw_frequency_hz, res.confidence,
                    res.rms, res.cents, res.octave_saptak, res.algorithm, res.octave_corrected, res.dsp_time_ms,
                )
            else:
                self._logger.info(
                    "SILENCE conf=%.3f rms=%.4f %.2fms",
                    res.confidence, res.rms, res.dsp_time_ms,
                )
        return res

    def detect(self, frame: np.ndarray, timestamp: float = 0.0) -> PitchEstimate:
        """Drop-in `PitchDetector` interface returning `PitchEstimate`."""
        res = self.detect_result(frame, timestamp=timestamp)
        return PitchEstimate(
            timestamp=res.timestamp,
            f0_hz=res.frequency_hz,
            confidence=res.confidence,
            aperiodicity=float(max(0.0, min(1.0, 1.0 - res.confidence))),
            voiced=res.is_voiced,
            rms=res.rms,
            rms_dbfs=res.rms_dbfs,
            dsp_time_ms=res.dsp_time_ms,
        )
