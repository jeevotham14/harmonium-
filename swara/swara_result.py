"""Structured detection result and live display formatter for Phase 2 swara tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PitchStability = Literal["SILENT", "STABLE", "VIBRATO", "GLIDING", "UNSTABLE"]


@dataclass(frozen=True)
class SwaraDetectionResult:
    """Rich continuous swara detection result (never discards raw detected Hz)."""

    is_voiced: bool
    timestamp: float

    # Continuous pitch retained from Phase 1
    frequency_hz: float          # Stabilized continuous F0 in Hz (0.0 if silent/unvoiced)
    raw_frequency_hz: float      # Unfiltered detector F0 in Hz (0.0 if silent/unvoiced)
    confidence: float            # [0.0 .. 1.0]

    # Relative to active Sa
    sa_hz: float                 # Active tonic reference (Hz)
    ratio_to_sa: float           # frequency_hz / sa_hz
    semitone_distance: float     # Continuous semitones from Madhya Sa (12 * log2(f0 / sa))
    cents_from_sa: float         # Continuous cents from Madhya Sa (1200 * log2(f0 / sa))

    # Swara & Saptak classification
    swara_index: int             # 0 (Sa) .. 11 (Ni), or -1 if unvoiced
    swara: str                   # 'Sa', 'Re', 'Ga', 'Ma', 'Pa', 'Dha', 'Ni', or '---'
    symbol: str                  # 'S', 'r', 'R', 'g', 'G', 'm', 'M', 'P', 'd', 'D', 'n', 'N', or '---'
    swara_type: str              # 'Shuddha', 'Komal', 'Tivra', or '---'
    saptak_index: int            # -1=Mandra, 0=Madhya, +1=Tara (0 if unvoiced)
    saptak: str                  # 'Mandra', 'Madhya', 'Tara', 'Ati-Mandra', 'Ati-Taar', or '---'
    display_symbol: str          # Classical notation e.g. '.P', 'G', "S'"
    target_cents: float          # Ideal target position in [0, 1200) for active tuning
    deviation_cents: float       # Signed cents deviation from nearest swara target

    # Dynamics / stability
    pitch_stability: PitchStability
    tuning: str                  # 'equal', 'just', or 'custom'
    label_held: bool = False     # True when hysteresis kept the previous swara label


def silent_swara_result(sa_hz: float, timestamp: float, tuning: str = "equal", confidence: float = 0.0) -> SwaraDetectionResult:
    """Return a clean silent/unvoiced `SwaraDetectionResult` without fabricating a swara."""
    return SwaraDetectionResult(
        is_voiced=False,
        timestamp=float(timestamp),
        frequency_hz=0.0,
        raw_frequency_hz=0.0,
        confidence=float(confidence),
        sa_hz=float(sa_hz),
        ratio_to_sa=0.0,
        semitone_distance=0.0,
        cents_from_sa=0.0,
        swara_index=-1,
        swara="---",
        symbol="---",
        swara_type="---",
        saptak_index=0,
        saptak="---",
        display_symbol="---",
        target_cents=0.0,
        deviation_cents=0.0,
        pitch_stability="SILENT",
        tuning=tuning,
        label_held=False,
    )


def format_live_swara_line(result: SwaraDetectionResult) -> str:
    """Format a compact single-line live readout matching the Phase 2 display spec."""
    if not result.is_voiced:
        return (
            f"Frequency: --- Hz | Swara: --- | Type: --- | Saptak: --- | "
            f"Sa: {result.sa_hz:.2f} Hz | Conf: {result.confidence:.2f} | Stability: SILENT"
        )
    dev_int = int(round(result.deviation_cents))
    dev_str = "0 cents" if dev_int == 0 else f"{dev_int:+d} cents"
    return (
        f"Frequency: {result.frequency_hz:.2f} Hz | Swara: {result.swara} | "
        f"Type: {result.swara_type} | Saptak: {result.saptak} | "
        f"Sa: {result.sa_hz:.2f} Hz | Deviation: {dev_str} | "
        f"Conf: {result.confidence:.2f} | Stability: {result.pitch_stability}"
    )
