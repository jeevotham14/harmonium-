"""Harmonium reed register and coupler definitions (modeled after Calcutta/Bina harmoniums)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReedLayer:
    """One brass reed rank within a harmonium register."""

    octave_shift: int       # -1 = Mandra (Bass), 0 = Madhya (Male), +1 = Taar (Female)
    gain: float             # Relative level of this reed rank
    detune_cents: float     # Authentic coupled-reed tuning offset (beating shimmer)
    brightness: float       # Relative upper-harmonic tilt (0.6=darker, 1.3=brighter)


@dataclass(frozen=True)
class HarmoniumRegister:
    name: str
    description: str
    layers: tuple[ReedLayer, ...]


REGISTERS: dict[str, HarmoniumRegister] = {
    "bass": HarmoniumRegister(
        name="bass",
        description="Mandra/Kharaj reed (-1 octave, deep warm foundation)",
        layers=(
            ReedLayer(octave_shift=-1, gain=0.88, detune_cents=-2.8, brightness=0.92),
            ReedLayer(octave_shift=-1, gain=0.45, detune_cents=3.2, brightness=0.82),
        ),
    ),
    "male": HarmoniumRegister(
        name="male",
        description="Madhya unison reed (classic vocal accompaniment)",
        layers=(
            ReedLayer(octave_shift=0, gain=0.85, detune_cents=-2.5, brightness=1.06),
            ReedLayer(octave_shift=0, gain=0.52, detune_cents=3.6, brightness=0.96),
        ),
    ),
    "female": HarmoniumRegister(
        name="female",
        description="Taar reed (+1 octave, bright piercing upper reed)",
        layers=(
            ReedLayer(octave_shift=1, gain=0.78, detune_cents=-2.2, brightness=1.12),
            ReedLayer(octave_shift=1, gain=0.44, detune_cents=3.8, brightness=1.02),
        ),
    ),
    "coupled_bm": HarmoniumRegister(
        name="coupled_bm",
        description="Bass + Male coupler (-1 & 0 octaves, traditional sathi tone)",
        layers=(
            ReedLayer(octave_shift=-1, gain=0.62, detune_cents=-3.0, brightness=0.90),
            ReedLayer(octave_shift=0, gain=0.78, detune_cents=-1.2, brightness=1.08),
            ReedLayer(octave_shift=0, gain=0.48, detune_cents=4.2, brightness=0.98),
        ),
    ),
    "coupled_mf": HarmoniumRegister(
        name="coupled_mf",
        description="Male + Female coupler (0 & +1 octaves, concert shimmer)",
        layers=(
            ReedLayer(octave_shift=0, gain=0.76, detune_cents=-2.6, brightness=1.06),
            ReedLayer(octave_shift=0, gain=0.44, detune_cents=3.8, brightness=0.95),
            ReedLayer(octave_shift=1, gain=0.48, detune_cents=1.8, brightness=1.12),
        ),
    ),
    "coupled_all": HarmoniumRegister(
        name="coupled_all",
        description="Full 3-reed coupler (Bass + Male + Female)",
        layers=(
            ReedLayer(octave_shift=-1, gain=0.52, detune_cents=-3.2, brightness=0.88),
            ReedLayer(octave_shift=0, gain=0.70, detune_cents=-1.4, brightness=1.08),
            ReedLayer(octave_shift=0, gain=0.42, detune_cents=4.4, brightness=0.96),
            ReedLayer(octave_shift=1, gain=0.36, detune_cents=2.0, brightness=1.10),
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
