"""Phase 4: Digital harmonium synthesizer, low-latency output, and vocal pitch following."""

from .follower import HarmoniumFollower
from .output import HarmoniumAudioOutput, OutputDiagnostics, render_demo_wav
from .registers import HarmoniumRegister, REGISTERS, ReedLayer, get_register
from .sampler import KeySample, SampledHarmonium
from .synth import HarmoniumEngine, HarmoniumState, midi_to_hz

__all__ = [
    "HarmoniumAudioOutput",
    "HarmoniumEngine",
    "HarmoniumFollower",
    "HarmoniumRegister",
    "HarmoniumState",
    "KeySample",
    "OutputDiagnostics",
    "REGISTERS",
    "ReedLayer",
    "SampledHarmonium",
    "get_register",
    "midi_to_hz",
    "render_demo_wav",
]
