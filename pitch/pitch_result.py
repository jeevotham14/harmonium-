"""Structured `PitchResult` returned by the unified multi-octave pitch engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from music.swara import hz_to_western_note

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def classify_saptak_label(freq_hz: float, sa_hz: Optional[float] = None) -> str:
    """Classify register as Mandra / Madhya / Tara Saptak.

    When `sa_hz` is known, uses exact Hindustani octave boundaries relative to `Sa`.
    Otherwise uses typical vocal pitch bands (`<165 Hz` Mandra, `165–392 Hz` Madhya,
    `>=392 Hz` Tara).
    """
    if freq_hz <= 0.0:
        return "---"
    if sa_hz is not None and sa_hz > 25.0:
        cents = 1200.0 * math.log2(freq_hz / sa_hz)
        if cents < -10.0:
            return "Mandra Saptak"
        if cents < 1190.0:
            return "Madhya Saptak"
        return "Tara Saptak"
    if freq_hz < 165.0:
        return "Mandra Saptak"
    if freq_hz < 392.0:
        return "Madhya Saptak"
    return "Tara Saptak"


@dataclass(frozen=True)
class PitchResult:
    """Rich single-frame continuous vocal pitch result (never locked to a fixed tonic)."""

    frequency_hz: float         # Stabilized continuous F0 in Hz (0.0 if unvoiced)
    raw_frequency_hz: float     # Unfiltered detector F0 in Hz (0.0 if unvoiced)
    confidence: float           # [0.0 .. 1.0]
    rms: float                  # Linear RMS energy
    rms_dbfs: float             # dBFS RMS energy
    note: str                   # Western note name e.g. 'C4', or '---' if unvoiced
    midi_note: int              # Nearest integer MIDI note (-1 if unvoiced)
    cents: float                # Cents deviation from nearest equal-tempered note (0.0 if unvoiced)
    octave_saptak: str          # 'Mandra Saptak', 'Madhya Saptak', 'Tara Saptak', or '---'
    is_voiced: bool             # True only when RMS, range, and confidence checks pass
    timestamp: float            # Monotonic timestamp (seconds)
    algorithm: str              # 'yin', 'autocorr', 'crepe', etc.
    octave_corrected: bool = False
    dsp_time_ms: float = 0.0


def build_pitch_result(
    *,
    frequency_hz: float,
    raw_frequency_hz: float,
    confidence: float,
    rms: float,
    rms_dbfs: float,
    is_voiced: bool,
    timestamp: float,
    algorithm: str,
    sa_hz: Optional[float] = None,
    octave_corrected: bool = False,
    dsp_time_ms: float = 0.0,
) -> PitchResult:
    """Construct a `PitchResult` with exact MIDI, note name, cents, and saptak label."""
    if not is_voiced or frequency_hz <= 0.0:
        return PitchResult(
            frequency_hz=0.0,
            raw_frequency_hz=0.0,
            confidence=float(confidence),
            rms=float(rms),
            rms_dbfs=float(rms_dbfs),
            note="---",
            midi_note=-1,
            cents=0.0,
            octave_saptak="---",
            is_voiced=False,
            timestamp=float(timestamp),
            algorithm=algorithm,
            octave_corrected=False,
            dsp_time_ms=float(dsp_time_ms),
        )

    note_label, cents_off = hz_to_western_note(frequency_hz)
    midi_float = 69.0 + 12.0 * math.log2(frequency_hz / 440.0)
    midi_int = int(round(midi_float))
    return PitchResult(
        frequency_hz=float(frequency_hz),
        raw_frequency_hz=float(raw_frequency_hz),
        confidence=float(confidence),
        rms=float(rms),
        rms_dbfs=float(rms_dbfs),
        note=note_label,
        midi_note=midi_int,
        cents=float(cents_off),
        octave_saptak=classify_saptak_label(frequency_hz, sa_hz=sa_hz),
        is_voiced=True,
        timestamp=float(timestamp),
        algorithm=algorithm,
        octave_corrected=bool(octave_corrected),
        dsp_time_ms=float(dsp_time_ms),
    )


def format_live_pitch_banner(result: PitchResult) -> str:
    """Render the clean terminal live pitch detection readout."""
    lines = [
        "========================================",
        "AI HINDUSTANI CLASSICAL HARMONIUM",
        "LIVE PITCH DETECTION",
        "========================================",
        "",
    ]
    if result.is_voiced:
        lines.extend([
            f"Detected Note: {result.note} (MIDI {result.midi_note})",
            f"Frequency: {result.frequency_hz:.2f} Hz (raw: {result.raw_frequency_hz:.2f} Hz)",
            f"Confidence: {result.confidence:.2f}",
            f"RMS: {result.rms:.4f} ({result.rms_dbfs:.1f} dBFS)",
            f"Cents Deviation: {result.cents:+.1f}",
            f"Octave: {result.octave_saptak}",
            f"Algorithm: {result.algorithm.upper()}{' [octave-corrected]' if result.octave_corrected else ''}",
            "Status: VOICE DETECTED",
        ])
    else:
        lines.extend([
            "Detected Note: ---",
            "Frequency: --- Hz",
            f"Confidence: {result.confidence:.2f}",
            f"RMS: {result.rms:.4f} ({result.rms_dbfs:.1f} dBFS)",
            "Cents Deviation: ---",
            "Octave: ---",
            f"Algorithm: {result.algorithm.upper()}",
            "Status: NO VOICE DETECTED",
        ])
    return "\n".join(lines)
