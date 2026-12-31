"""Automatic tonic (Sa) estimation for Hindustani classical vocal audio.

Approach (raga-agnostic, real-time, non-blocking):
1. Accumulates confident voiced F0 observations over a rolling window.
2. Weights each frame by pitch confidence and optional melodic stability
   (sustained nyasa swaras weigh more heavily than passing taan notes).
3. Builds a 1-cent resolution circular pitch-class histogram (1200 bins)
   smoothed with a periodic Gaussian kernel to tolerate vibrato/intonation.
4. Scores each candidate tonic `c` with a lightweight Hindustani harmonic
   template: Sa (`c`) + Pa (`c + 702 cents`) + Ma (`c + 498 cents`).
   Using `w_sa > w_pa > w_ma` ensures:
   - Single sustained Sa resolves accurately to Sa itself (not Ma or Pa).
   - Balanced Sa + Pa alap phrases resolve cleanly to Sa rather than Pa.
5. Places the detected pitch class into the singer's Madhya Sa octave using
   the lower-middle percentile of the voiced F0 history (or the median when
   the sung span is narrow).
6. Supports manual override and explicit lock/unlock for live performances.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from .swara import hz_to_western_note

TonicSource = Literal["calibrating", "auto", "locked", "manual"]

_REF_HZ = 110.0  # Arbitrary fixed reference for pitch-class folding (A2)
_PA_OFFSET_BINS = 702  # Just fifth (3/2) ~ 701.96 cents
_MA_OFFSET_BINS = 498  # Just fourth (4/3) ~ 498.04 cents


@dataclass(frozen=True)
class TonicCandidate:
    hz: float
    score: float
    note_label: str
    note_cents_off: float


@dataclass(frozen=True)
class TonicEstimate:
    sa_hz: Optional[float]
    source: TonicSource
    confidence: float                     # Normalized [0, 1] certainty / dominance
    voiced_samples: int
    note_label: str
    note_cents_off: float
    top_candidates: tuple[TonicCandidate, ...]


def _circular_gaussian_smooth(hist: np.ndarray, sigma_bins: float) -> np.ndarray:
    """Smooth a 1200-bin circular histogram using FFT convolution."""
    n = hist.shape[0]
    freqs = np.fft.rfftfreq(n)
    # Continuous Gaussian spectrum evaluated at discrete cycles/bin
    kernel_fft = np.exp(-2.0 * (np.pi * sigma_bins * freqs) ** 2)
    return np.fft.irfft(np.fft.rfft(hist) * kernel_fft, n=n)


def _fold_to_octave(hz: float, low_hz: float, high_hz: float) -> float:
    """Shift `hz` by octaves into [low_hz, high_hz] if possible."""
    val = hz
    while val < low_hz and val * 2.0 <= high_hz * 1.5:
        val *= 2.0
    while val > high_hz and val * 0.5 >= low_hz * 0.5:
        val *= 0.5
    return val


class TonicDetector:
    """Streaming automatic Sa estimator with manual override and locking."""

    def __init__(
        self,
        min_tonic_hz: float = 80.0,
        max_tonic_hz: float = 450.0,
        max_observations: int = 3500,
        min_voiced_frames: int = 20,
        update_interval_frames: int = 12,
        min_input_confidence: float = 0.65,
        sigma_cents: float = 12.0,
        pa_weight: float = 0.65,
        ma_weight: float = 0.20,
        stability_weighting: bool = True,
        manual_tonic_hz: Optional[float] = None,
    ) -> None:
        if min_tonic_hz <= 0 or max_tonic_hz <= min_tonic_hz:
            raise ValueError("Invalid tonic frequency bounds.")
        self.min_tonic_hz = float(min_tonic_hz)
        self.max_tonic_hz = float(max_tonic_hz)
        self.min_voiced_frames = int(min_voiced_frames)
        self.update_interval_frames = int(max(1, update_interval_frames))
        self.min_input_confidence = float(min_input_confidence)
        self.sigma_cents = float(sigma_cents)
        self.pa_weight = float(pa_weight)
        self.ma_weight = float(ma_weight)
        self.stability_weighting = bool(stability_weighting)

        # Store (f0_hz, weight, pc_bin)
        self._obs: deque[tuple[float, float, int]] = deque(maxlen=int(max_observations))
        self._prev_f0_hz: Optional[float] = None
        self._frames_since_update = 0

        self._manual_hz: Optional[float] = None
        self._locked = False
        self._current: TonicEstimate = TonicEstimate(
            sa_hz=None,
            source="calibrating",
            confidence=0.0,
            voiced_samples=0,
            note_label="---",
            note_cents_off=0.0,
            top_candidates=(),
        )

        if manual_tonic_hz is not None:
            self.set_manual_tonic(manual_tonic_hz)

    @property
    def current(self) -> TonicEstimate:
        return self._current

    def set_manual_tonic(self, sa_hz: float) -> TonicEstimate:
        if sa_hz <= 20.0 or sa_hz >= 2000.0:
            raise ValueError(f"Manual tonic Hz out of range: {sa_hz}")
        self._manual_hz = float(sa_hz)
        self._locked = True
        note, cents_off = hz_to_western_note(self._manual_hz)
        cand = TonicCandidate(self._manual_hz, 1.0, note, cents_off)
        self._current = TonicEstimate(
            sa_hz=self._manual_hz,
            source="manual",
            confidence=1.0,
            voiced_samples=len(self._obs),
            note_label=note,
            note_cents_off=cents_off,
            top_candidates=(cand,),
        )
        return self._current

    def clear_manual_tonic(self) -> TonicEstimate:
        self._manual_hz = None
        self._locked = False
        return self.recompute()

    def lock(self) -> TonicEstimate:
        """Freeze the currently detected tonic."""
        if self._current.sa_hz is not None:
            self._locked = True
            src: TonicSource = "manual" if self._manual_hz is not None else "locked"
            self._current = TonicEstimate(
                sa_hz=self._current.sa_hz,
                source=src,
                confidence=self._current.confidence,
                voiced_samples=self._current.voiced_samples,
                note_label=self._current.note_label,
                note_cents_off=self._current.note_cents_off,
                top_candidates=self._current.top_candidates,
            )
        return self._current

    def unlock(self) -> TonicEstimate:
        """Resume automatic tonic updates."""
        if self._manual_hz is not None:
            self._manual_hz = None
        self._locked = False
        return self.recompute()

    def reset(self) -> None:
        self._obs.clear()
        self._prev_f0_hz = None
        self._frames_since_update = 0
        if self._manual_hz is not None:
            self.set_manual_tonic(self._manual_hz)
        else:
            self._locked = False
            self._current = TonicEstimate(
                sa_hz=None,
                source="calibrating",
                confidence=0.0,
                voiced_samples=0,
                note_label="---",
                note_cents_off=0.0,
                top_candidates=(),
            )

    def update(self, f0_hz: float, confidence: float, voiced: bool) -> TonicEstimate:
        """Ingest one vocal pitch estimate and periodically refresh auto Sa."""
        if not voiced or f0_hz <= 0.0 or confidence < self.min_input_confidence:
            self._prev_f0_hz = None
            return self._current

        weight = float(confidence)
        if self.stability_weighting and self._prev_f0_hz is not None and self._prev_f0_hz > 0.0:
            delta_cents = abs(1200.0 * math.log2(f0_hz / self._prev_f0_hz))
            # Sustained notes (delta < ~10 cents/hop) keep full weight; rapid sweeps fade slightly
            stability = 1.0 / (1.0 + (delta_cents / 25.0) ** 2)
            weight *= 0.25 + 0.75 * stability

        self._prev_f0_hz = f0_hz
        pc_bin = int(round(1200.0 * math.log2(f0_hz / _REF_HZ))) % 1200
        self._obs.append((f0_hz, weight, pc_bin))

        if self._locked:
            return self._current

        self._frames_since_update += 1
        should_recompute = (
            len(self._obs) >= self.min_voiced_frames
            and (
                self._current.sa_hz is None
                or self._frames_since_update >= self.update_interval_frames
            )
        )
        if should_recompute:
            self._frames_since_update = 0
            return self.recompute()
        return self._current

    def _bin_to_madhya_hz(self, pc_bin: float, f0_array: np.ndarray) -> float:
        """Convert a pitch-class bin [0, 1200) to the best matching Madhya Sa octave."""
        base_hz = _REF_HZ * (2.0 ** (pc_bin / 1200.0))

        # Check vocal pitch span: for a narrow phrase (e.g., single sustained Sa),
        # snap directly to the octave closest to the median sung pitch.
        # For a wider ragic span, anchor near the 30th percentile (typical Sa placement).
        p10, p30, p50, p90 = np.percentile(f0_array, [10, 30, 50, 90])
        span_cents = 1200.0 * math.log2(max(p90, 1e-6) / max(p10, 1e-6))
        anchor_hz = float(p50 if span_cents < 350.0 else p30)

        # Find k so base_hz * 2^k is closest in log-frequency to anchor_hz
        k = round(math.log2(anchor_hz / base_hz))
        candidate_hz = base_hz * (2.0 ** k)

        # Keep inside configured vocal tonic bounds if shifting stays reasonable
        return _fold_to_octave(candidate_hz, self.min_tonic_hz, self.max_tonic_hz)

    def _find_top_peaks(self, scores: np.ndarray, k: int = 3, min_sep_bins: int = 45) -> list[int]:
        """Greedy circular non-maximum suppression to surface distinct candidate tonics."""
        order = np.argsort(scores)[::-1]
        selected: list[int] = []
        for idx in order:
            b = int(idx)
            if all(min((b - s) % 1200, (s - b) % 1200) >= min_sep_bins for s in selected):
                selected.append(b)
                if len(selected) >= k:
                    break
        return selected

    def recompute(self) -> TonicEstimate:
        """Run harmonic-template tonic estimation over the current observation buffer."""
        if self._manual_hz is not None:
            return self.set_manual_tonic(self._manual_hz)

        n_obs = len(self._obs)
        if n_obs < self.min_voiced_frames:
            self._current = TonicEstimate(
                sa_hz=None,
                source="calibrating",
                confidence=0.0,
                voiced_samples=n_obs,
                note_label="---",
                note_cents_off=0.0,
                top_candidates=(),
            )
            return self._current

        hist = np.zeros(1200, dtype=np.float64)
        f0s = np.empty(n_obs, dtype=np.float64)
        for i, (f0, weight, pc_bin) in enumerate(self._obs):
            f0s[i] = f0
            hist[pc_bin] += weight

        smooth = _circular_gaussian_smooth(hist, sigma_bins=self.sigma_cents)
        max_h = float(np.max(smooth))
        if max_h <= 1e-12:
            return self._current
        norm_h = smooth / max_h

        # Hindustani harmonic template: Sa + w_pa * Pa + w_ma * Ma
        scores = (
            norm_h
            + self.pa_weight * np.roll(norm_h, -_PA_OFFSET_BINS)
            + self.ma_weight * np.roll(norm_h, -_MA_OFFSET_BINS)
        )

        # Normalize relative to maximum theoretical template score
        max_possible = 1.0 + self.pa_weight + self.ma_weight
        peak_bins = self._find_top_peaks(scores, k=3, min_sep_bins=45)
        best_bin = peak_bins[0]

        # Parabolic sub-bin refinement around the winning peak
        y0 = float(scores[(best_bin - 1) % 1200])
        y1 = float(scores[best_bin])
        y2 = float(scores[(best_bin + 1) % 1200])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.0
        if abs(denom) > 1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
        refined_bin = (best_bin + delta) % 1200.0

        sa_hz = self._bin_to_madhya_hz(refined_bin, f0s)

        # Confidence combines:
        # 1) peak sharpness vs runner-up (ambiguity guard)
        # 2) evidence strength from the template (single note vs Sa+Pa confirmed)
        # 3) sample count ramp (reaches full weight after ~120 voiced frames ~ 0.7 s)
        best_score = y1
        runner_up = float(scores[peak_bins[1]]) if len(peak_bins) > 1 else 0.0
        margin = max(0.0, (best_score - runner_up) / max(best_score, 1e-9))
        template_fit = min(1.0, best_score / max_possible)
        sample_factor = min(1.0, n_obs / max(120.0, float(self.min_voiced_frames)))
        conf = float(np.clip(sample_factor * (0.45 * template_fit + 0.55 * margin + 0.20), 0.0, 1.0))

        # Build candidate list with normalized scores
        candidates: list[TonicCandidate] = []
        for b in peak_bins:
            c_hz = self._bin_to_madhya_hz(float(b), f0s)
            c_note, c_off = hz_to_western_note(c_hz)
            c_score = float(np.clip(scores[b] / max_possible, 0.0, 1.0))
            candidates.append(TonicCandidate(c_hz, c_score, c_note, c_off))

        # Gentle EMA smoothing on Sa Hz when shifting within ±25 cents (prevents flicker)
        if (
            self._current.sa_hz is not None
            and self._current.source == "auto"
            and abs(1200.0 * math.log2(sa_hz / self._current.sa_hz)) < 25.0
        ):
            sa_hz = 0.7 * self._current.sa_hz + 0.3 * sa_hz

        note_label, note_off = hz_to_western_note(sa_hz)
        self._current = TonicEstimate(
            sa_hz=sa_hz,
            source="auto",
            confidence=conf,
            voiced_samples=n_obs,
            note_label=note_label,
            note_cents_off=note_off,
            top_candidates=tuple(candidates),
        )
        return self._current
