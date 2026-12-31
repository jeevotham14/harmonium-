"""Harmonium reed register and coupler definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReedLayer:
    """One brass reed rank within a harmonium register."""

    octave_shift: int       # -1 = Mandra (Bass), 0 = Madhya (Male), +1 = Taar (Female)
    gain: float             # Relative level of this reed rank
    detune_cents: float     # Subtle tuning offset for natural coupled-reed shimmer
    brightness: float       # Relative upper-harmonic tilt (0.5=darker, 1.2=brighter)


@dataclass(frozen=True)
class HarmoniumRegister:
    name: str
    description: str
    layers: tuple[ReedLayer, ...]


REGISTERS: dict[str, HarmoniumRegister] = {
    "bass": HarmoniumRegister(
        name="bass",
        description="Mandra/Kharaj reed (-1 octave, warm deep foundation)",
        layers=(
            ReedLayer(octave_shift=-1, gain=0.88, detune_cents=-1.2, brightness=0.85),
            ReedLayer(octave_shift=-1, gain=0.32, detune_cents=1.6, brightness=0.70),
        ),
    ),
    "male": HarmoniumRegister(
        name="male",
        description="Madhya unison reed (classic vocal accompaniment)",
        layers=(
            ReedLayer(octave_shift=0, gain=0.85, detune_cents=-1.0, brightness=1.0),
            ReedLayer(octave_shift=0, gain=0.36, detune_cents=1.8, brightness=0.88),
        ),
    ),
    "female": HarmoniumRegister(
        name="female",
        description="Taar reed (+1 octave, bright upper voice)",
        layers=(
            ReedLayer(octave_shift=1, gain=0.75, detune_cents=-1.1, brightness=1.08),
            ReedLayer(octave_shift=1, gain=0.30, detune_cents=1.9, brightness=0.92),
        ),
    ),
    "coupled_bm": HarmoniumRegister(
        name="coupled_bm",
        description="Bass + Male coupler (-1 & 0 octaves, rich traditional sathi tone)",
        layers=(
            ReedLayer(octave_shift=-1, gain=0.52, detune_cents=-1.4, brightness=0.82),
            ReedLayer(octave_shift=0, gain=0.72, detune_cents=0.0, brightness=1.0),
            ReedLayer(octave_shift=0, gain=0.28, detune_cents=2.1, brightness=0.85),
        ),
    ),
    "coupled_mf": HarmoniumRegister(
        name="coupled_mf",
        description="Male + Female coupler (0 & +1 octaves, bright concert blend)",
        layers=(
            ReedLayer(octave_shift=0, gain=0.72, detune_cents=-1.2, brightness=0.98),
            ReedLayer(octave_shift=1, gain=0.42, detune_cents=1.4, brightness=1.05),
            ReedLayer(octave_shift=0, gain=0.24, detune_cents=2.0, brightness=0.86),
        ),
    ),
    "coupled_all": HarmoniumRegister(
        name="coupled_all",
        description="Full 3-reed coupler (Bass + Male + Female)",
        layers=(
            ReedLayer(octave_shift=-1, gain=0.42, detune_cents=-1.5, brightness=0.80),
            ReedLayer(octave_shift=0, gain=0.62, detune_cents=0.0, brightness=1.0),
            ReedLayer(octave_shift=0, gain=0.24, detune_cents=2.2, brightness=0.85),
            ReedLayer(octave_shift=1, gain=0.30, detune_cents=1.3, brightness=1.05),
        ),
    ),
}


def get_register(name: str) -> HarmoniumRegister:
    key = name.strip().lower()
    if key not in REGISTERS:
        raise ValueError(
            f"Unknown harmonium register {name!r}. Valid options: {sorted(REGISTERS)}"
        )
    return REGISTERS[key]
