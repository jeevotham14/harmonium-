"""Adaptive real-time tempo, matra, and Teentaal cycle (Sam/Tali/Khali) tracker.

Tracks the live tabla performance directly (never depends exclusively on manual BPM):
1. Estimates dominant matra tempo (BPM) from recent inter-onset intervals (IOIs) using
   octave-folded Gaussian histogram voting across `[min_bpm, max_bpm]`.
2. Adapts smoothly to tempo variations (accelerando / decelerando) and imperfect human
   timing via gentle alpha-beta phase-locked beat tracking.
3. Aligns the 16-matra Teentaal cycle to **Sam** by cross-correlating the observed
   circular bayan (bass-drum) profile against Teentaal's canonical bass signature
   (matras 10-13 `Tin Tin Ta | Ta` form a unique dry Khali pocket!).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .stroke_detector import TablaStroke
from .taal import TaalDefinition, get_taal


@dataclass(frozen=True)
class TaalState:
    taal_name: str
    num_matras: int
    locked: bool                        # True once tempo + cycle estimate has enough evidence
    estimated_bpm: Optional[float]
    tempo_confidence: float             # [0..1]
    current_matra: int                  # 1..num_matras (1-indexed)
    vibhag: int                         # 1..len(vibhags)
    beat_phase: float                   # [0..1) progress within current matra
    marker: str                         # 'SAM', 'TALI', 'KHALI', or ''
    expected_bol: str
    sam_confidence: float               # [0..1]
    matras_until_sam: int               # 0 on Sam, else 1..num_matras-1
    time_to_next_sam_s: Optional[float]
    cycle_count: int
    stroke_count: int


class TaalTracker:
    """Real-time adaptive tabla beat & taal cycle tracker (Teentaal default)."""

    def __init__(
        self,
        taal: str | TaalDefinition = "teentaal",
        min_bpm: float = 45.0,
        max_bpm: float = 220.0,
        initial_bpm: Optional[float] = None,
        phase_gain: float = 0.25,
        tempo_gain: float = 0.14,
        profile_decay: float = 0.94,
    ) -> None:
        self.taal: TaalDefinition = get_taal(taal) if isinstance(taal, str) else taal
        self.min_bpm = float(min_bpm)
        self.max_bpm = float(max_bpm)
        self.phase_gain = float(phase_gain)
        self.tempo_gain = float(tempo_gain)
        self.profile_decay = float(profile_decay)

        self._stroke_times: deque[float] = deque(maxlen=28)
        self._stroke_count = 0
        self._cycle_count = 0

        self._period_s: Optional[float] = (60.0 / initial_bpm) if initial_bpm else None
        self._tempo_conf: float = 0.35 if initial_bpm else 0.0
        self._last_beat_t: Optional[float] = None
        self._raw_beat_index: int = 0

        # Circular observed profiles indexed by `raw_beat_index % num_matras`
        n = self.taal.num_matras
        self._bass_sum = np.zeros(n, dtype=np.float64)
        self._bass_cnt = np.zeros(n, dtype=np.float64)
        self._accent_sum = np.zeros(n, dtype=np.float64)
        self._sam_offset: int = 0
        self._sam_conf: float = 0.0

        self._last_time_s: float = 0.0
        self._latest_state = self._make_state(0.0)

    @property
    def current(self) -> TaalState:
        return self._latest_state

    def reset(self) -> None:
        self._stroke_times.clear()
        self._stroke_count = 0
        self._cycle_count = 0
        self._period_s = None
        self._tempo_conf = 0.0
        self._last_beat_t = None
        self._raw_beat_index = 0
        self._bass_sum.fill(0.0)
        self._bass_cnt.fill(0.0)
        self._accent_sum.fill(0.0)
        self._sam_offset = 0
        self._sam_conf = 0.0
        self._last_time_s = 0.0
        self._latest_state = self._make_state(0.0)

    def _estimate_period_from_iois(self) -> tuple[Optional[float], float]:
        """Robust tempo estimate from recent stroke IOIs using octave-folded Gaussian voting."""
        if len(self._stroke_times) < 4:
            return None, 0.0

        times = list(self._stroke_times)
        iois: list[float] = []
        min_p = 60.0 / self.max_bpm
        max_p = 60.0 / self.min_bpm

        for a, b in zip(times, times[1:]):
            dt = b - a
            if dt <= 0.08 or dt > 2.8:
                continue
            # Fold subdivisions (dugun) or missed beats into [min_p, max_p]
            while dt < min_p:
                dt *= 2.0
            while dt > max_p:
                dt *= 0.5
            iois.append(dt)

        if len(iois) < 3:
            return None, 0.0

        # Evaluate candidate BPM grid (1-BPM resolution) with Gaussian IOI voting
        bpm_grid = np.arange(self.min_bpm, self.max_bpm + 0.5, 1.0, dtype=np.float64)
        period_grid = 60.0 / bpm_grid
        scores = np.zeros_like(bpm_grid)
        arr = np.asarray(iois, dtype=np.float64)
        # Weight newer IOIs higher so tempo changes adapt faster!
        weights = np.linspace(0.5, 1.0, arr.size)
        for ioi, w in zip(arr, weights):
            # Log-period Gaussian kernel (sigma ~ 0.065 octaves ≈ ±4.5% BPM)
            log_diff = np.log2(period_grid / ioi)
            scores += w * np.exp(-0.5 * (log_diff / 0.065) ** 2)

        best_idx = int(np.argmax(scores))
        best_period = float(period_grid[best_idx])
        # Refine with weighted IOIs near best_period
        near = [dt for dt in iois if abs(math.log2(dt / best_period)) <= 0.14]
        if near:
            best_period = float(np.median(near))
        conf = float(np.clip(scores[best_idx] / max(float(np.sum(weights)), 1e-6), 0.0, 1.0))
        return best_period, conf

    def _align_sam(self) -> None:
        """Align Teentaal cycle rotation so Sam (matra 1) matches the observed bayan profile."""
        n = self.taal.num_matras
        observed_hits = float(np.sum(self._bass_cnt))
        if observed_hits < 12.0:
            self._sam_conf = 0.0
            return

        avg_bass = np.where(self._bass_cnt > 1e-6, self._bass_sum / np.maximum(self._bass_cnt, 1e-6), 0.5)
        # Center around mean and normalize via Pearson correlation so score is scale-invariant
        centered_obs = avg_bass - float(np.mean(avg_bass))
        tmpl = np.asarray(self.taal.bayan_pattern, dtype=np.float64)
        centered_tmpl = tmpl - float(np.mean(tmpl))
        obs_norm = float(np.linalg.norm(centered_obs))
        tmpl_norm = float(np.linalg.norm(centered_tmpl))
        denom = max(obs_norm * tmpl_norm, 1e-6)

        accent_norm = self._accent_sum / (float(np.max(self._accent_sum)) + 1e-6)
        scores = np.empty(n, dtype=np.float64)
        for offset in range(n):
            rolled = np.roll(centered_obs, -offset)
            corr = float(np.dot(rolled, centered_tmpl)) / denom
            scores[offset] = corr + 0.18 * float(accent_norm[offset])

        order = np.argsort(scores)[::-1]
        best = int(order[0])
        best_val = float(scores[best])
        evidence = min(1.0, self._stroke_count / 24.0)
        self._sam_offset = best
        # Map correlation [0..1] cleanly to confidence [0..1]
        self._sam_conf = float(np.clip(evidence * max(0.0, best_val), 0.0, 1.0))

    def _advance_clock(self, now_s: float) -> None:
        if self._period_s is None or self._last_beat_t is None:
            return
        while (now_s - self._last_beat_t) >= self._period_s:
            self._last_beat_t += self._period_s
            self._raw_beat_index += 1
            if ((self._raw_beat_index - self._sam_offset) % self.taal.num_matras) == 0:
                self._cycle_count += 1

    def _make_state(self, now_s: float) -> TaalState:
        n = self.taal.num_matras
        if self._period_s is None or self._last_beat_t is None:
            return TaalState(
                taal_name=self.taal.name,
                num_matras=n,
                locked=False,
                estimated_bpm=None,
                tempo_confidence=0.0,
                current_matra=1,
                vibhag=1,
                beat_phase=0.0,
                marker=self.taal.marker_for_matra(1),
                expected_bol=self.taal.bol_for_matra(1),
                sam_confidence=0.0,
                matras_until_sam=0,
                time_to_next_sam_s=None,
                cycle_count=0,
                stroke_count=self._stroke_count,
            )

        bpm = 60.0 / self._period_s
        phase = max(0.0, min(0.999, (now_s - self._last_beat_t) / max(self._period_s, 1e-4)))
        matra_idx = (self._raw_beat_index - self._sam_offset) % n
        matra = matra_idx + 1
        matras_until_sam = (n - matra_idx) % n
        time_to_sam = ((n - matra_idx) - phase) * self._period_s
        if time_to_sam < 0.0:
            time_to_sam = 0.0

        return TaalState(
            taal_name=self.taal.name,
            num_matras=n,
            locked=(self._tempo_conf >= 0.45 and self._stroke_count >= 5),
            estimated_bpm=round(bpm, 1),
            tempo_confidence=round(self._tempo_conf, 3),
            current_matra=matra,
            vibhag=self.taal.vibhag_for_matra(matra),
            beat_phase=round(phase, 3),
            marker=self.taal.marker_for_matra(matra),
            expected_bol=self.taal.bol_for_matra(matra),
            sam_confidence=round(self._sam_conf, 3),
            matras_until_sam=matras_until_sam,
            time_to_next_sam_s=round(time_to_sam, 2),
            cycle_count=self._cycle_count,
            stroke_count=self._stroke_count,
        )

    def on_stroke(self, stroke: TablaStroke) -> TaalState:
        """Ingest one detected tabla stroke and update tempo, beat phase, and Sam alignment."""
        t = stroke.timestamp_s
        self._last_time_s = max(self._last_time_s, t)
        self._stroke_times.append(t)
        self._stroke_count += 1

        # 1. Estimate / adapt tempo from IOIs
        est_period, est_conf = self._estimate_period_from_iois()
        if est_period is not None:
            if self._period_s is None:
                self._period_s = est_period
                self._tempo_conf = est_conf
                self._last_beat_t = t
                self._raw_beat_index = 0
            else:
                # Smoothly track tempo changes (accelerando / decelerando)
                diff_ratio = abs(math.log2(est_period / self._period_s))
                gain = self.tempo_gain if diff_ratio < 0.25 else 0.30
                self._period_s = (1.0 - gain) * self._period_s + gain * est_period
                self._tempo_conf = 0.7 * self._tempo_conf + 0.3 * est_conf

        if self._period_s is None or self._last_beat_t is None:
            self._latest_state = self._make_state(t)
            return self._latest_state

        # 2. Advance beat clock & gently phase-lock to human timing (ignore tiny off-beat subdivisions)
        self._advance_clock(t)
        dt_since_beat = t - self._last_beat_t
        if dt_since_beat > 0.5 * self._period_s:
            # Closer to upcoming beat -> advance index and pull beat time slightly toward stroke
            self._raw_beat_index += 1
            err = dt_since_beat - self._period_s
            self._last_beat_t += self._period_s + self.phase_gain * err
            on_beat = abs(err) <= 0.30 * self._period_s
            if ((self._raw_beat_index - self._sam_offset) % self.taal.num_matras) == 0:
                self._cycle_count += 1
        else:
            err = dt_since_beat
            self._last_beat_t += self.phase_gain * err
            on_beat = abs(err) <= 0.30 * self._period_s

        # 3. Record bayan (bass) presence and accent into circular taal profile on beat hits
        if on_beat:
            b_idx = self._raw_beat_index % self.taal.num_matras
            self._bass_sum *= self.profile_decay
            self._bass_cnt *= self.profile_decay
            self._accent_sum *= self.profile_decay
            bass_val = 1.0 if stroke.kind in ("bass_open", "accent") else 0.0
            self._bass_sum[b_idx] += bass_val
            self._bass_cnt[b_idx] += 1.0
            if stroke.kind == "accent":
                self._accent_sum[b_idx] += stroke.strength
            self._align_sam()

        self._latest_state = self._make_state(t)
        return self._latest_state

    def advance(self, now_s: float) -> TaalState:
        """Advance beat clock between strokes for smooth real-time matra display."""
        self._last_time_s = max(self._last_time_s, now_s)
        self._advance_clock(now_s)
        self._latest_state = self._make_state(now_s)
        return self._latest_state

    def format_matra_grid(self) -> str:
        """Render a crisp 16-matra Teentaal visual indicator (X=Sam, 2/3=Tali, 0=Khali)."""
        st = self._latest_state
        n = self.taal.num_matras
        parts: list[str] = []
        acc = 0
        vib_ends = set()
        for v in self.taal.vibhags:
            acc += v
            vib_ends.add(acc)
        for m in range(1, n + 1):
            lbl = "X" if m == 1 else ("0" if m in self.taal.khali_matras else ("T" if m in self.taal.tali_matras else str(m)))
            if st.locked and m == st.current_matra:
                parts.append(f"[{lbl}]")
            else:
                parts.append(lbl)
            if m in vib_ends and m < n:
                parts.append("|")
        return " ".join(parts)
