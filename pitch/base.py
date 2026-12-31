"""Abstract interfaces and data types for vocal pitch detection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PitchEstimate:
    """Single-frame continuous vocal pitch estimate (unquantized)."""

    timestamp: float       # Monotonic perf_counter timestamp of captured audio block
    f0_hz: float           # Continuous fundamental frequency in Hz (0.0 if unvoiced)
    confidence: float      # Periodicity-based confidence in [0.0, 1.0]
    aperiodicity: float    # YIN CMND minimum in [0.0, 1.0] (lower = more periodic)
    voiced: bool           # True when energy, confidence, and range checks pass
    rms: float             # Frame RMS amplitude (linear)
    rms_dbfs: float        # Frame RMS amplitude (dBFS)
    dsp_time_ms: float     # Wall-clock processing time for this frame (ms)


class PitchDetector(ABC):
    """Base interface allowing YIN, pYIN, or neural trackers (e.g., CREPE) to swap cleanly."""

    @abstractmethod
    def detect(self, frame: np.ndarray, timestamp: float = 0.0) -> PitchEstimate:
        """Estimate continuous F0 and confidence from a mono float32 frame."""
