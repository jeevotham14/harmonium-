"""Polyphonic multi-sampled acoustic harmonium player (real WAV note recordings).

Drop mono/stereo WAV recordings of real harmonium keys into a folder named by note
or MIDI number (e.g., `C3.wav`, `C#3.wav`, `D3.wav`, `60.wav`, `G4.wav`).
Optional register subfolders (`bass/`, `male/`, `female/`) are also supported.

Features:
- Nearest-note multi-sample selection across octaves (minimizes pitch-shift artifacts).
- Cubic (Catmull-Rom) fractional-delay interpolation for smooth continuous pitch bends.
- Equal-power crossfaded sustain loops (zero loop-seam clicks!).
- Polyphonic voices + smooth ADSR + volume/register controls matching HarmoniumEngine.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import resample_poly

from music.swara import parse_tonic_spec


@dataclass(frozen=True)
class KeySample:
    midi_note: int
    base_hz: float
    data: np.ndarray        # Mono float32 samples
    loop_start: int
    loop_end: int
    crossfade: int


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


def _cubic_interp(data: np.ndarray, pos: float) -> float:
    """4-point Catmull-Rom cubic interpolation for clean pitch-shifted reed samples."""
    n = data.size
    i = int(pos)
    t = pos - i
    p0 = float(data[max(0, i - 1)])
    p1 = float(data[min(n - 1, i)])
    p2 = float(data[min(n - 1, i + 1)])
    p3 = float(data[min(n - 1, i + 2)])
    a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3
    b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
    c = -0.5 * p0 + 0.5 * p2
    d = p1
    return ((a * t + b) * t + c) * t + d


class _SampleVoice:
    def __init__(self) -> None:
        self.active = False
        self.gate = False
        self.midi_note: Optional[int] = None
        self.sample: Optional[KeySample] = None
        self.pos = 0.0
        self.target_hz = 240.0
        self.current_hz = 240.0
        self.velocity = 0.85
        self.env = 0.0


class SampledHarmonium:
    """Multi-sampled real harmonium WAV player with smooth loops & continuous pitch."""

    def __init__(
        self,
        sample_dir: str | Path,
        sample_rate: int = 44100,
        volume: float = 0.75,
        attack_ms: float = 16.0,
        release_ms: float = 95.0,
        pitch_glide_ms: float = 10.0,
        max_polyphony: int = 8,
    ) -> None:
        self.sample_dir = Path(sample_dir)
        self.sample_rate = int(sample_rate)
        self._lock = threading.Lock()
        self._volume = float(np.clip(volume, 0.0, 1.0))
        self.attack_ms = float(max(2.0, attack_ms))
        self.release_ms = float(max(5.0, release_ms))
        self.pitch_glide_ms = float(max(1.0, pitch_glide_ms))

        if not self.sample_dir.exists():
            raise FileNotFoundError(f"Harmonium sample directory not found: {self.sample_dir}")

        self.banks: dict[str, list[KeySample]] = {}
        # Check optional register subfolders first
        for sub in ("bass", "male", "female"):
            subdir = self.sample_dir / sub
            if subdir.is_dir():
                loaded = self._load_folder(subdir)
                if loaded:
                    self.banks[sub] = loaded

        root_loaded = self._load_folder(self.sample_dir)
        if root_loaded:
            self.banks["default"] = root_loaded

        if not self.banks:
            raise ValueError(
                f"No usable harmonium note WAV files found in {self.sample_dir}. "
                "Name files like C3.wav, C#3.wav, D3.wav, F#3.wav, or MIDI numbers (60.wav)."
            )
        self._active_bank = "male" if "male" in self.banks else next(iter(self.banks.keys()))
        self._voices = [_SampleVoice() for _ in range(max_polyphony)]
        self._cont_voice = _SampleVoice()

    def _load_folder(self, folder: Path) -> list[KeySample]:
        import soundfile as sf

        # Load exact measured base frequencies from notes_catalog.json if present
        exact_hz_by_file: dict[str, float] = {}
        cat_path = folder / "notes_catalog.json"
        if cat_path.exists():
            try:
                cat_data = json.loads(cat_path.read_text(encoding="utf-8"))
                for entry in cat_data.get("notes", []):
                    fname = entry.get("wav_file")
                    fhz = entry.get("frequency_hz")
                    if fname and fhz:
                        exact_hz_by_file[str(fname)] = float(fhz)
            except Exception:
                pass

        loaded: list[KeySample] = []
        for wav in sorted(folder.glob("*.wav")):
            midi = _stem_to_midi(wav.stem)
            if midi is None:
                continue
            raw, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            mono = np.mean(raw, axis=1, dtype=np.float32)
            if int(sr) != self.sample_rate:
                g = gcd(self.sample_rate, int(sr))
                mono = resample_poly(mono, self.sample_rate // g, int(sr) // g).astype(np.float32)
            peak = float(np.max(np.abs(mono))) if mono.size else 0.0
            if peak > 1e-4:
                mono = mono / peak * 0.85
            if mono.size < 256:
                continue
            loop_start = int(0.28 * mono.size)
            loop_end = max(loop_start + 128, int(0.84 * mono.size))
            loop_end = min(loop_end, mono.size - 3)
            crossfade = min(1024, (loop_end - loop_start) // 4)
            base_hz = exact_hz_by_file.get(wav.name, 440.0 * (2.0 ** ((midi - 69.0) / 12.0)))
            loaded.append(
                KeySample(
                    midi_note=midi,
                    base_hz=base_hz,
                    data=mono,
                    loop_start=loop_start,
                    loop_end=loop_end,
                    crossfade=crossfade,
                )
            )
        return sorted(loaded, key=lambda s: s.midi_note)

    @property
    def samples(self) -> list[KeySample]:
        return self.banks[self._active_bank]

    def set_volume(self, volume: float) -> None:
        with self._lock:
            self._volume = float(np.clip(volume, 0.0, 1.0))

    def set_register(self, register: str) -> None:
        key = register.strip().lower()
        with self._lock:
            if key in self.banks:
                self._active_bank = key

    def _pick_sample(self, freq_hz: float) -> KeySample:
        target_midi = 69.0 + 12.0 * math.log2(max(freq_hz, 20.0) / 440.0)
        return min(self.banks[self._active_bank], key=lambda s: abs(s.midi_note - target_midi))

    def note_on(
        self,
        midi_note: int,
        velocity: float = 0.85,
        freq_hz_override: Optional[float] = None,
    ) -> None:
        hz = float(freq_hz_override) if freq_hz_override is not None else 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))
        with self._lock:
            v = next((x for x in self._voices if x.midi_note == midi_note), None)
            if v is None:
                v = next((x for x in self._voices if not x.active), None)
            if v is None:
                v = min(self._voices, key=lambda x: x.env)
            v.active = True
            v.gate = True
            v.midi_note = midi_note
            v.sample = self._pick_sample(hz)
            v.pos = 0.0
            v.target_hz = hz
            v.current_hz = hz
            v.velocity = float(np.clip(velocity, 0.0, 1.0))

    def note_off(self, midi_note: int) -> None:
        with self._lock:
            for v in self._voices:
                if v.midi_note == midi_note:
                    v.gate = False

    def set_continuous_pitch(self, freq_hz: float, gate: bool, velocity: float = 0.85) -> None:
        with self._lock:
            if gate and freq_hz > 25.0:
                v = self._cont_voice
                if not v.active or not v.gate or v.sample is None:
                    v.sample = self._pick_sample(freq_hz)
                    v.pos = 0.0
                    v.current_hz = float(freq_hz)
                v.active = True
                v.gate = True
                v.target_hz = float(freq_hz)
                v.velocity = float(np.clip(velocity, 0.0, 1.0))
            else:
                self._cont_voice.gate = False

    def all_notes_off(self) -> None:
        with self._lock:
            self._cont_voice.gate = False
            for v in self._voices:
                v.gate = False

    def set_bellows(self, pressure: float) -> None:
        pass

    def set_timbre(self, timbre: float) -> None:
        pass

    def set_pitch_bend(self, semitones: float) -> None:
        pass

    def state(self):
        from .synth import HarmoniumState

        with self._lock:
            active_midi = sum(1 for v in self._voices if v.active)
            active_cont = 1 if self._cont_voice.active else 0
            return HarmoniumState(
                active_voices=active_midi + active_cont,
                continuous_gate=self._cont_voice.gate,
                current_freq_hz=self._cont_voice.current_hz if self._cont_voice.active else 0.0,
                register=f"sampled:{self._active_bank}",
                volume=self._volume,
                timbre=1.0,
                pitch_bend_semitones=0.0,
                peak_level=0.0,
            )

    def _render_voice(self, v: _SampleVoice, num_frames: int) -> np.ndarray:
        if not v.active or v.sample is None:
            return np.zeros(num_frames, dtype=np.float64)

        s = v.sample
        out = np.zeros(num_frames, dtype=np.float64)
        atk_step = 1.0 / max(1.0, (self.attack_ms * 0.001) * self.sample_rate)
        rel_coeff = math.exp(-1.0 / max(1.0, (self.release_ms * 0.001) * self.sample_rate * 0.35))
        glide_coeff = math.exp(-1.0 / max(1.0, (self.pitch_glide_ms * 0.001) * self.sample_rate))
        loop_len = max(1, s.loop_end - s.loop_start)
        xf = s.crossfade

        for i in range(num_frames):
            if v.gate:
                v.env = min(1.0, v.env + atk_step)
            else:
                v.env *= rel_coeff
                if v.env < 1e-4:
                    v.env = 0.0
                    v.active = False
                    v.midi_note = None
                    break

            v.current_hz = v.target_hz + (v.current_hz - v.target_hz) * glide_coeff
            rate = v.current_hz / s.base_hz

            val = _cubic_interp(s.data, v.pos)
            # Equal-power loop crossfade near loop_end eliminates seam clicks
            if xf > 0 and v.pos >= (s.loop_end - xf):
                fade_t = min(1.0, (v.pos - (s.loop_end - xf)) / float(xf))
                wrap_pos = s.loop_start + (v.pos - (s.loop_end - xf))
                wrap_val = _cubic_interp(s.data, wrap_pos)
                val = math.cos(fade_t * 0.5 * math.pi) * val + math.sin(fade_t * 0.5 * math.pi) * wrap_val

            out[i] = val * v.env * v.velocity
            v.pos += rate
            if v.pos >= s.loop_end:
                v.pos -= loop_len
        return out

    def render(self, num_frames: int) -> np.ndarray:
        if num_frames <= 0:
            return np.empty(0, dtype=np.float32)
        with self._lock:
            mix = np.zeros(num_frames, dtype=np.float64)
            active = [v for v in ([self._cont_voice] + self._voices) if v.active]
            for v in active:
                mix += self._render_voice(v, num_frames)
            if len(active) > 1:
                mix *= 1.0 / math.sqrt(min(len(active), 4) * 0.7)
            return np.clip(mix * self._volume, -0.98, 0.98).astype(np.float32)
