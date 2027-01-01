"""Configurable Hindustani classical swara mapping engine (Phase 2).

Converts continuous fundamental frequency (Hz) relative to any singer-calibrated
tonic (Sa) into:
- Frequency ratio (`f0 / Sa`)
- Continuous semitone distance and cents from Sa
- Nearest swara (Sa, Re, Ga, Ma, Pa, Dha, Ni) and type (Shuddha, Komal, Tivra)
- Saptak (Mandra, Madhya, Tara, Ati-Mandra, Ati-Taar)
- Signed deviation in cents (never discards or quantizes the input frequency)
"""

from __future__ import annotations

import math
from typing import Optional

from .saptak_detector import SaptakDetector
from .swara_config import SWARA_TABLE, SwaraConfig
from .swara_result import SwaraDetectionResult, silent_swara_result


def _circular_diff_cents(a: float, b: float) -> float:
    """Return signed shortest angular distance (a - b) in [-600, +600) cents."""
    return ((a - b + 600.0) % 1200.0) - 600.0


class HindustaniSwaraMapper:
    """Maps continuous frequencies relative to a configurable Sa (never hardcoded to C)."""

    def __init__(self, config: Optional[SwaraConfig] = None) -> None:
        self.config = config or SwaraConfig()
        self._targets = self.config.target_cents_table()
        self._saptak = SaptakDetector()

    @property
    def target_cents(self) -> tuple[float, ...]:
        return self._targets

    def target_frequency_hz(self, swara_index: int, sa_hz: float, saptak_index: int = 0) -> float:
        """Compute the ideal reference Hz for a given swara index and saptak relative to `sa_hz`."""
        if not (0 <= swara_index < 12):
            raise ValueError(f"swara_index must be in [0, 11], got {swara_index}")
        if sa_hz <= 0.0:
            raise ValueError(f"sa_hz must be positive, got {sa_hz}")
        cents = self._targets[swara_index] + 1200.0 * saptak_index
        return float(sa_hz * (2.0 ** (cents / 1200.0)))

    def map_to_index(
        self,
        frequency_hz: float,
        sa_hz: float,
        swara_index: int,
        *,
        raw_frequency_hz: Optional[float] = None,
        confidence: float = 1.0,
        timestamp: float = 0.0,
        pitch_stability: str = "STABLE",
        label_held: bool = False,
    ) -> SwaraDetectionResult:
        """Map `frequency_hz` against a specific swara index (used by hysteresis tracker)."""
        ratio = frequency_hz / sa_hz
        cents_from_sa = 1200.0 * math.log2(ratio)
        semitone_dist = cents_from_sa / 100.0
        cents_in_oct = cents_from_sa % 1200.0
        target_c = self._targets[swara_index]
        dev_c = _circular_diff_cents(cents_in_oct, target_c)
        saptak_idx, saptak_name = self._saptak.detect_from_swara(cents_from_sa, target_c, dev_c)
        sym, swara_name, swara_type, _, _ = SWARA_TABLE[swara_index]
        return SwaraDetectionResult(
            is_voiced=True,
            timestamp=float(timestamp),
            frequency_hz=float(frequency_hz),
            raw_frequency_hz=float(raw_frequency_hz if raw_frequency_hz is not None else frequency_hz),
            confidence=float(confidence),
            sa_hz=float(sa_hz),
            ratio_to_sa=float(ratio),
            semitone_distance=float(semitone_dist),
            cents_from_sa=float(cents_from_sa),
            swara_index=swara_index,
            swara=swara_name,
            symbol=sym,
            swara_type=swara_type,
            saptak_index=saptak_idx,
            saptak=saptak_name,
            display_symbol=self._saptak.format_symbol(sym, saptak_idx),
            target_cents=float(target_c),
            deviation_cents=float(dev_c),
            pitch_stability=pitch_stability,  # type: ignore[arg-type]
            tuning=self.config.tuning,
            label_held=bool(label_held),
        )

    def map_frequency(
        self,
        frequency_hz: float,
        sa_hz: float,
        *,
        raw_frequency_hz: Optional[float] = None,
        confidence: float = 1.0,
        timestamp: float = 0.0,
        pitch_stability: str = "STABLE",
    ) -> SwaraDetectionResult:
        """Map a continuous frequency in Hz relative to `sa_hz` to its nearest swara."""
        if sa_hz <= 0.0:
            raise ValueError(f"sa_hz must be positive, got {sa_hz}")
        if frequency_hz <= 0.0:
            return silent_swara_result(sa_hz=sa_hz, timestamp=timestamp, tuning=self.config.tuning, confidence=confidence)

        cents_in_oct = (1200.0 * math.log2(frequency_hz / sa_hz)) % 1200.0
        best_idx = 0
        best_abs = abs(_circular_diff_cents(cents_in_oct, self._targets[0]))
        for idx in range(1, 12):
            d = abs(_circular_diff_cents(cents_in_oct, self._targets[idx]))
            if d < best_abs:
                best_abs = d
                best_idx = idx
        return self.map_to_index(
            frequency_hz,
            sa_hz,
            best_idx,
            raw_frequency_hz=raw_frequency_hz,
            confidence=confidence,
            timestamp=timestamp,
            pitch_stability=pitch_stability,
        )
