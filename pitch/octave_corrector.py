"""Evidence-based octave and harmonic-confusion error corrector.

Solves classic F0 tracking errors where:
- Strong 2nd/3rd harmonics (`440 Hz`, `660 Hz`) masquerade as the fundamental (`220 Hz`).
- A weak subharmonic (`f0 / 2`) briefly locks instead of the true fundamental (`f0`).

Never forces a correction without clear spectral or temporal-continuity evidence!
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np


class OctaveCorrector:
    """Corrects likely 0.5x, 2x, and 3x harmonic errors using spectrum + continuity."""

    def __init__(
        self,
        sample_rate: int,
        fmin_hz: float = 65.0,
        fmax_hz: float = 1000.0,
        harmonic_ratio_min: float = 0.20,
        continuity_cents: float = 180.0,
        history_len: int = 8,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.fmin_hz = float(fmin_hz)
        self.fmax_hz = float(fmax_hz)
        self.harmonic_ratio_min = float(harmonic_ratio_min)
        self.continuity_cents = float(continuity_cents)
        self._history: deque[float] = deque(maxlen=int(max(3, history_len)))

    def reset(self) -> None:
        self._history.clear()

    @staticmethod
    def _band_energy(freqs: np.ndarray, mag: np.ndarray, target_hz: float, tol_ratio: float = 0.045) -> float:
        lo = target_hz * (1.0 - tol_ratio)
        hi = target_hz * (1.0 + tol_ratio)
        mask = (freqs >= lo) & (freqs <= hi)
        if not np.any(mask):
            return 0.0
        return float(np.max(mag[mask]))

    def _median_history_hz(self) -> Optional[float]:
        if len(self._history) < 2:
            return None
        vals = sorted(self._history)
        return vals[len(vals) // 2]

    def correct(
        self,
        f0_hz: float,
        confidence: float,
        frame: Optional[np.ndarray] = None,
    ) -> tuple[float, bool]:
        """Return `(corrected_hz, was_corrected)`.

        Uses both:
        1. **Spectral harmonic evidence** (when `frame` is provided): checks whether
           a strong fundamental actually exists at `f0 / 2` or `f0 / 3` (classic case
           of strong overtones outshining the fundamental!).
        2. **Temporal continuity**: checks whether a sudden single-frame `0.5x` or `2x`
           jump contradicts the settled recent pitch history.
        """
        if f0_hz <= 0.0:
            return 0.0, False

        chosen = float(f0_hz)
        corrected = False

        # 1. Spectral harmonic confusion check (e.g. 220 Hz voice misread as 440 or 660 Hz!)
        if frame is not None and frame.size >= 256:
            x = np.asarray(frame, dtype=np.float64)
            x = x - float(np.mean(x))
            win = np.hanning(x.size)
            mag = np.abs(np.fft.rfft(x * win))
            freqs = np.fft.rfftfreq(x.size, d=1.0 / self.sample_rate)

            e_curr = self._band_energy(freqs, mag, chosen)
            if e_curr > 1e-6:
                for div in (2, 3):
                    cand = chosen / float(div)
                    if cand < self.fmin_hz:
                        continue
                    e_sub = self._band_energy(freqs, mag, cand)
                    # Require BOTH real energy at the subharmonic AND supporting harmonics
                    # in between (e.g. for div=3 on 660->220, 440 Hz should also be strong!)
                    if e_sub / e_curr >= self.harmonic_ratio_min:
                        if div == 2:
                            # Confirm odd harmonic (1.5 * chosen = 3 * cand) or strong fundamental
                            e_3 = self._band_energy(freqs, mag, cand * 3.0)
                            if (e_sub / e_curr >= 0.35) or (e_3 / e_curr >= 0.25):
                                chosen = cand
                                corrected = True
                                break
                        elif div == 3:
                            e_2 = self._band_energy(freqs, mag, cand * 2.0)
                            if e_2 / e_curr >= 0.25 and e_sub / e_curr >= 0.22:
                                chosen = cand
                                corrected = True
                                break

        # 2. Temporal continuity check against recent confident pitch history
        med_hz = self._median_history_hz()
        if not corrected and med_hz is not None and confidence < 0.96:
            for factor in (0.5, 2.0):
                cand = chosen * factor
                if not (self.fmin_hz <= cand <= self.fmax_hz):
                    continue
                err_raw = abs(1200.0 * math.log2(chosen / med_hz))
                err_cand = abs(1200.0 * math.log2(cand / med_hz))
                # Only flip when the octave-adjusted pitch matches history far better
                if err_raw > 950.0 and err_cand < self.continuity_cents:
                    chosen = cand
                    corrected = True
                    break

        # Update history only with plausible in-range pitches
        if self.fmin_hz <= chosen <= self.fmax_hz:
            self._history.append(chosen)
        return chosen, corrected
