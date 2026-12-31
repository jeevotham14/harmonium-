"""Real-time tabla onset detection and bayan/dayan stroke classification."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

StrokeKind = Literal["bass_open", "treble_dry", "accent"]


@dataclass(frozen=True)
class TablaStroke:
    timestamp_s: float
    strength: float          # Normalized onset flux strength
    low_energy: float        # Bayan / bass band RMS (55-260 Hz)
    high_energy: float       # Dayan / treble band RMS (280-2600 Hz)
    bass_ratio: float        # low / (low + high) in [0..1]
    kind: StrokeKind


class TablaStrokeDetector:
    """Detects percussive tabla strokes from the independent tabla mic stream."""

    def __init__(
        self,
        sample_rate: int = 44100,
        frame_size: int = 1024,
        hop_size: int = 256,
        min_rms: float = 0.015,
        onset_multiplier: float = 2.4,
        refractory_s: float = 0.115,
        bass_ratio_threshold: float = 0.38,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_size = int(frame_size)
        self.hop_size = int(hop_size)
        self.min_rms = float(min_rms)
        self.onset_multiplier = float(onset_multiplier)
        self.refractory_s = float(refractory_s)
        self.bass_ratio_threshold = float(bass_ratio_threshold)

        self._window = np.hanning(self.frame_size).astype(np.float64)
        self._freqs = np.fft.rfftfreq(self.frame_size, d=1.0 / self.sample_rate)
        self._low_mask = (self._freqs >= 55.0) & (self._freqs <= 260.0)
        self._high_mask = (self._freqs >= 280.0) & (self._freqs <= 2600.0)

        self._ring = np.zeros(self.frame_size, dtype=np.float32)
        self._samples_until_hop = self.frame_size
        self._prev_mag: Optional[np.ndarray] = None
        self._flux_hist: deque[float] = deque(maxlen=64)
        self._strength_hist: deque[float] = deque(maxlen=32)
        self._last_onset_t: float = -1e9
        self._frame_idx = 0

        # Track sustained bayan energy right after each stroke (bayan blooms slightly over 20-80ms!)
        self._pending_stroke: Optional[tuple[float, float, float, float]] = None  # (t, strength, high_e, low_e_max)
        self._pending_frames = 0
        self._stroke_count = 0

    @property
    def stroke_count(self) -> int:
        return self._stroke_count

    def reset(self) -> None:
        self._ring.fill(0.0)
        self._samples_until_hop = self.frame_size
        self._prev_mag = None
        self._flux_hist.clear()
        self._strength_hist.clear()
        self._last_onset_t = -1e9
        self._frame_idx = 0
        self._pending_stroke = None
        self._pending_frames = 0
        self._stroke_count = 0

    def _finalize_pending(self) -> TablaStroke:
        assert self._pending_stroke is not None
        ts, strength, high_e, low_e = self._pending_stroke
        bass_ratio = low_e / max(low_e + high_e, 1e-12)
        self._strength_hist.append(strength)
        med_str = float(np.median(self._strength_hist)) if self._strength_hist else strength

        if strength >= med_str * 1.45 and bass_ratio >= self.bass_ratio_threshold * 0.85:
            kind: StrokeKind = "accent"
        elif bass_ratio >= self.bass_ratio_threshold:
            kind = "bass_open"
        else:
            kind = "treble_dry"

        self._stroke_count += 1
        self._pending_stroke = None
        self._pending_frames = 0
        return TablaStroke(
            timestamp_s=ts,
            strength=strength,
            low_energy=low_e,
            high_energy=high_e,
            bass_ratio=round(bass_ratio, 3),
            kind=kind,
        )

    def push_samples(
        self,
        samples: np.ndarray,
        base_timestamp_s: Optional[float] = None,
    ) -> list[TablaStroke]:
        """Feed mono float32 tabla audio; returns zero or more finalized `TablaStroke`s."""
        if samples.size == 0:
            return []

        strokes: list[TablaStroke] = []
        idx = 0
        total = samples.shape[0]
        arr = np.asarray(samples, dtype=np.float32)

        while idx < total:
            take = min(self._samples_until_hop, total - idx)
            chunk = arr[idx : idx + take]
            if take >= self.frame_size:
                self._ring[:] = chunk[-self.frame_size :]
            else:
                self._ring[:-take] = self._ring[take:]
                self._ring[-take:] = chunk
            idx += take
            self._samples_until_hop -= take

            if self._samples_until_hop <= 0:
                self._samples_until_hop = self.hop_size
                t_s = (
                    float(base_timestamp_s) + (self._frame_idx * self.hop_size) / float(self.sample_rate)
                    if base_timestamp_s is not None
                    else (self._frame_idx * self.hop_size + self.frame_size * 0.5) / float(self.sample_rate)
                )
                self._frame_idx += 1

                frame = self._ring.astype(np.float64)
                rms = float(np.sqrt(np.mean(frame * frame)))
                mag = np.abs(np.fft.rfft(frame * self._window))

                low_e = float(np.sqrt(np.mean(mag[self._low_mask] ** 2))) if np.any(self._low_mask) else 0.0
                high_e = float(np.sqrt(np.mean(mag[self._high_mask] ** 2))) if np.any(self._high_mask) else 0.0

                # Update pending stroke bass peak over ~45 ms after onset (bayan resonance blooms!)
                if self._pending_stroke is not None:
                    pt, pstr, phigh, plow = self._pending_stroke
                    self._pending_stroke = (pt, pstr, max(phigh, high_e), max(plow, low_e))
                    self._pending_frames += 1
                    if self._pending_frames >= 7:
                        strokes.append(self._finalize_pending())

                if self._prev_mag is None:
                    self._prev_mag = mag
                    continue

                # Half-wave rectified spectral flux emphasizes crisp percussive attacks
                diff = mag - self._prev_mag
                flux = float(np.sum(np.maximum(diff, 0.0))) / max(mag.size, 1)
                self._prev_mag = mag

                # Compute adaptive threshold BEFORE appending current flux spike
                if len(self._flux_hist) >= 6:
                    vals = np.asarray(self._flux_hist, dtype=np.float64)
                    med = float(np.median(vals))
                    mad = float(np.median(np.abs(vals - med))) + 1e-4
                    thresh = max(med + self.onset_multiplier * mad, 0.08)
                else:
                    thresh = 0.25
                self._flux_hist.append(flux)

                if (
                    rms >= self.min_rms
                    and flux > thresh
                    and (t_s - self._last_onset_t) >= self.refractory_s
                ):
                    if self._pending_stroke is not None:
                        strokes.append(self._finalize_pending())
                    self._last_onset_t = t_s
                    self._pending_stroke = (t_s, flux, high_e, low_e)
                    self._pending_frames = 0

        return strokes

    def flush(self) -> list[TablaStroke]:
        """Finalize any trailing stroke at end of offline file replay."""
        if self._pending_stroke is not None:
            return [self._finalize_pending()]
        return []
