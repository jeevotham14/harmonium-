"""Optional real-sample harmonium wavetable player (for authentic recorded reed samples).

Drop mono WAV recordings of individual harmonium keys into a directory named with
MIDI note numbers or Western note names (e.g., `C3.wav`, `F#3.wav`, `60.wav`, `C4.wav`)
and `SampledHarmonium` will select the nearest recorded sample and pitch-shift it
smoothly with zero clicks using linear interpolation + loop crossfade.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from music.swara import parse_tonic_spec


@dataclass(frozen=True)
class KeySample:
    midi_note: int
    base_hz: float
    data: np.ndarray        # Mono float32 samples
    loop_start: int
    loop_end: int


def _stem_to_midi(stem: str) -> Optional[int]:
    s = stem.strip()
    if s.isdigit():
        n = int(s)
        if 24 <= n <= 108:
            return n
    try:
        hz = parse_tonic_spec(s)
    except ValueError:
        return None
    return int(round(69.0 + 12.0 * math.log2(hz / 440.0)))


class SampledHarmonium:
    """Plays real recorded harmonium WAV note samples with continuous pitch shifting."""

    def __init__(self, sample_dir: str | Path, sample_rate: int = 44100, volume: float = 0.75) -> None:
        import soundfile as sf

        self.sample_dir = Path(sample_dir)
        self.sample_rate = int(sample_rate)
        self.volume = float(np.clip(volume, 0.0, 1.0))
        self.samples: list[KeySample] = []

        if not self.sample_dir.exists():
            raise FileNotFoundError(f"Harmonium sample directory not found: {self.sample_dir}")

        for wav in sorted(self.sample_dir.glob("*.wav")):
            midi = _stem_to_midi(wav.stem)
            if midi is None:
                continue
            raw, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            mono = np.mean(raw, axis=1, dtype=np.float32)
            if sr != self.sample_rate:
                from math import gcd
                from scipy.signal import resample_poly

                g = gcd(self.sample_rate, int(sr))
                mono = resample_poly(mono, self.sample_rate // g, int(sr) // g).astype(np.float32)
            peak = float(np.max(np.abs(mono))) if mono.size else 0.0
            if peak > 1e-4:
                mono = mono / peak * 0.85
            loop_start = int(0.25 * mono.size)
            loop_end = max(loop_start + 64, int(0.85 * mono.size))
            self.samples.append(
                KeySample(
                    midi_note=midi,
                    base_hz=440.0 * (2.0 ** ((midi - 69.0) / 12.0)),
                    data=mono,
                    loop_start=loop_start,
                    loop_end=min(loop_end, mono.size - 1),
                )
            )

        if not self.samples:
            raise ValueError(
                f"No usable harmonium note WAV files found in {self.sample_dir}. "
                "Name files like C3.wav, D3.wav, F#3.wav, or MIDI numbers (60.wav)."
            )
        self._samples_sorted = sorted(self.samples, key=lambda s: s.midi_note)
        self._active_sample: Optional[KeySample] = None
        self._pos = 0.0
        self._env = 0.0
        self._gate = False
        self._target_hz = 240.0

    def _pick_sample(self, freq_hz: float) -> KeySample:
        target_midi = 69.0 + 12.0 * math.log2(max(freq_hz, 20.0) / 440.0)
        return min(self._samples_sorted, key=lambda s: abs(s.midi_note - target_midi))

    def set_continuous_pitch(self, freq_hz: float, gate: bool) -> None:
        if gate and freq_hz > 25.0:
            self._target_hz = float(freq_hz)
            if not self._gate or self._active_sample is None:
                self._active_sample = self._pick_sample(freq_hz)
                self._pos = 0.0
            self._gate = True
        else:
            self._gate = False

    def render(self, num_frames: int) -> np.ndarray:
        if self._active_sample is None or num_frames <= 0:
            return np.zeros(max(0, num_frames), dtype=np.float32)

        s = self._active_sample
        rate = self._target_hz / s.base_hz
        out = np.zeros(num_frames, dtype=np.float32)
        loop_len = max(1, s.loop_end - s.loop_start)
        atk_step = 1.0 / max(1.0, 0.015 * self.sample_rate)
        rel_coeff = math.exp(-1.0 / max(1.0, 0.08 * self.sample_rate))

        for i in range(num_frames):
            if self._gate:
                self._env = min(1.0, self._env + atk_step)
            else:
                self._env *= rel_coeff
                if self._env < 1e-4:
                    self._env = 0.0
                    break
            p = int(self._pos)
            frac = self._pos - p
            if p + 1 < s.data.size:
                val = (1.0 - frac) * float(s.data[p]) + frac * float(s.data[p + 1])
            else:
                val = float(s.data[-1])
            out[i] = val * self._env * self.volume
            self._pos += rate
            if self._pos >= s.loop_end:
                self._pos -= loop_len
        return out
