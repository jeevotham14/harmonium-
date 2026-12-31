"""Hindustani classical swara mapping with continuous cent deviation preservation.

Important: This module NEVER discards or quantizes the input frequency.
Every `SwaraReading` preserves the exact input `f0_hz`, continuous `cents_from_sa`,
and signed `deviation_cents` from the nearest swara target so ornaments (meend,
andolan, kan, gamak, shruti nuance) remain intact.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

TuningSystem = Literal["just", "equal"]

# 12 Hindustani swara positions within one saptak (octave).
# Symbol conventions: lowercase = komal, uppercase = shuddha (except 'M' = tivra Ma, 'm' = shuddha Ma).
SWARA_DEFINITIONS: tuple[tuple[str, str, float, float], ...] = (
    # (symbol, full_name, equal_temp_cents, just_intonation_cents)
    ("S", "Shadja (Sa)", 0.0, 0.0),
    ("r", "Komal Rishabh (re)", 100.0, 111.73),     # 16/15
    ("R", "Shuddha Rishabh (Re)", 200.0, 203.91),   # 9/8
    ("g", "Komal Gandhar (ga)", 300.0, 315.64),     # 6/5
    ("G", "Shuddha Gandhar (Ga)", 400.0, 386.31),   # 5/4
    ("m", "Shuddha Madhyam (Ma)", 500.0, 498.04),   # 4/3
    ("M", "Tivra Madhyam (Ma')", 600.0, 590.22),    # 45/32
    ("P", "Pancham (Pa)", 700.0, 701.96),           # 3/2
    ("d", "Komal Dhaivat (dha)", 800.0, 813.69),    # 8/5
    ("D", "Shuddha Dhaivat (Dha)", 900.0, 884.36),  # 5/3
    ("n", "Komal Nishad (ni)", 1000.0, 1017.60),    # 9/5
    ("N", "Shuddha Nishad (Ni)", 1100.0, 1088.27),  # 15/8
)

SAPTAK_NAMES: dict[int, str] = {
    -2: "Ati-Mandra",
    -1: "Mandra",
    0: "Madhya",
    1: "Taar",
    2: "Ati-Taar",
}

_WESTERN_NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NOTE_TO_SEMITONE = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}
_NOTE_REGEX = re.compile(r"^([A-Ga-g][#b]?)(-?\d)?$")


@dataclass(frozen=True)
class SwaraReading:
    """Continuous Hindustani swara mapping relative to a tonic (Sa)."""

    f0_hz: float              # Original continuous frequency (unquantized)
    sa_hz: float              # Active tonic frequency (Madhya Sa)
    ratio_to_sa: float        # f0_hz / sa_hz
    cents_from_sa: float      # Signed continuous cents from Madhya Sa
    cents_in_octave: float    # Wrapped continuous cents in [0, 1200)
    swara_index: int          # 0 (Sa) .. 11 (Ni)
    swara: str                # Compact symbol (S, r, R, g, G, m, M, P, d, D, n, N)
    swara_name: str           # Full name (e.g., "Shuddha Gandhar (Ga)")
    saptak: int               # -1=Mandra, 0=Madhya, +1=Taar, etc.
    saptak_name: str          # Human-readable saptak name
    display_symbol: str       # Classical notation hint (e.g., ".P", "G", "S'")
    target_cents: float       # Ideal swara cents in [0, 1200) for chosen tuning
    deviation_cents: float    # Signed deviation from nearest swara target (preserves microtones)
    tuning: TuningSystem


def format_saptak_symbol(symbol: str, saptak: int) -> str:
    """Render saptak dots/ticks in compact ASCII (e.g., '.P' Mandra, 'G' Madhya, \"S'\" Taar)."""
    if saptak == 0:
        return symbol
    if saptak < 0:
        return ("." * abs(saptak)) + symbol
    return symbol + ("'" * saptak)


def hz_to_western_note(freq_hz: float) -> tuple[str, float]:
    """Return nearest Western equal-temperament note name (A4=440) and cents offset."""
    if freq_hz <= 0.0:
        return "---", 0.0
    midi = 69.0 + 12.0 * math.log2(freq_hz / 440.0)
    nearest = int(round(midi))
    cents_off = (midi - nearest) * 100.0
    note = _WESTERN_NOTES[nearest % 12]
    octave = (nearest // 12) - 1
    return f"{note}{octave}", cents_off


def parse_tonic_spec(spec: str, default_octave: int = 3) -> float:
    """Parse a manual tonic specification as Hz ('240', '146.83') or note name ('C#3', 'D4', 'Bb').

    When octave is omitted on a note name, defaults to octave 3 (common male/tanpura range;
    use e.g. 'G4' or '240' for higher female tonics).
    """
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty tonic specification.")

    # Direct numeric frequency in Hz
    try:
        hz = float(raw)
    except ValueError:
        hz = -1.0
    else:
        if hz <= 20.0 or hz >= 2000.0:
            raise ValueError(f"Manual tonic frequency must be in (20, 2000) Hz, got {hz}")
        return hz

    match = _NOTE_REGEX.match(raw)
    if not match:
        raise ValueError(
            f"Cannot parse tonic {spec!r}. Use Hz (e.g. '240', '146.83') "
            f"or note name (e.g. 'C#3', 'D4', 'Bb3')."
        )
    note_part = match.group(1).upper()
    oct_part = match.group(2)
    semitone = _NOTE_TO_SEMITONE[note_part]
    octave = int(oct_part) if oct_part is not None else default_octave
    midi = (octave + 1) * 12 + semitone
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _circular_signed_diff_cents(a: float, b: float) -> float:
    """Return signed shortest distance (a - b) wrapped to [-600, +600) cents."""
    return ((a - b + 600.0) % 1200.0) - 600.0


class SwaraMapper:
    """Maps continuous vocal F0 (Hz) to Hindustani swara, saptak, and cent deviation."""

    def __init__(self, tuning: TuningSystem = "just") -> None:
        if tuning not in ("just", "equal"):
            raise ValueError(f"Unsupported tuning {tuning!r}; expected 'just' or 'equal'.")
        self.tuning: TuningSystem = tuning
        self._targets = tuple(
            defn[3] if tuning == "just" else defn[2]
            for defn in SWARA_DEFINITIONS
        )

    def map_frequency(self, f0_hz: float, sa_hz: float) -> SwaraReading:
        if f0_hz <= 0.0:
            raise ValueError(f"f0_hz must be positive, got {f0_hz}")
        if sa_hz <= 0.0:
            raise ValueError(f"sa_hz must be positive, got {sa_hz}")

        ratio = f0_hz / sa_hz
        cents_from_sa = 1200.0 * math.log2(ratio)
        cents_in_octave = cents_from_sa % 1200.0

        best_idx = 0
        best_dev = _circular_signed_diff_cents(cents_in_octave, self._targets[0])
        for idx in range(1, len(self._targets)):
            dev = _circular_signed_diff_cents(cents_in_octave, self._targets[idx])
            if abs(dev) < abs(best_dev):
                best_idx = idx
                best_dev = dev

        # Compute saptak using nearest swara's unwrapped position so 1190 cents near Sa
        # is classified as Taar Sa (+1, -10 cents) rather than Madhya Sa (0)!
        unwrapped_target = cents_from_sa - best_dev
        saptak = int(round((unwrapped_target - self._targets[best_idx]) / 1200.0))

        sym, full_name, _, _ = SWARA_DEFINITIONS[best_idx]
        saptak_name = SAPTAK_NAMES.get(saptak, f"Octave {saptak:+d}")

        return SwaraReading(
            f0_hz=f0_hz,
            sa_hz=sa_hz,
            ratio_to_sa=ratio,
            cents_from_sa=cents_from_sa,
            cents_in_octave=cents_in_octave,
            swara_index=best_idx,
            swara=sym,
            swara_name=full_name,
            saptak=saptak,
            saptak_name=saptak_name,
            display_symbol=format_saptak_symbol(sym, saptak),
            target_cents=self._targets[best_idx],
            deviation_cents=best_dev,
            tuning=self.tuning,
        )
