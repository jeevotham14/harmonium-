"""Variation-tolerant mukhda recognizer (subsequence DTW + swara edit similarity).

Handles realistic Hindustani performance variations without brittle exact-note matching:
- Tempo stretch / rubato (handled naturally by DTW warping)
- Inserted *kan* grace notes or brief ornamentations (handled by edit distance & DTW)
- Microtonal drift / vibrato (±25–45 cents)
- Occasional octave wrap / register shift when comparing base swaras
- Incremental template adaptation after high-confidence repeat performances
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

from accompaniment.phrase_detector import VocalPhrase
from music.swara import SWARA_DEFINITIONS
from pitch.trajectory import TrajectoryPoint
from raga.raga_definition import strip_saptak, symbol_to_cents
from .profile import MukhdaProfile, compress_swaras, filter_transient_swaras

_SWARA_SEMITONE = {d[0]: i for i, d in enumerate(SWARA_DEFINITIONS)}


def _swara_cost(a: str, b: str) -> float:
    """Perceptual substitution cost between two swara tokens in `[0.0 .. 1.0]`."""
    if a == b:
        return 0.0
    ba, bb = strip_saptak(a), strip_saptak(b)
    if ba == bb:
        # Same swara in a different octave -> gentle penalty
        return 0.22
    sa = _SWARA_SEMITONE.get(ba)
    sb = _SWARA_SEMITONE.get(bb)
    if sa is None or sb is None:
        return 1.0
    semi = abs(sa - sb)
    if semi == 1:
        # Adjacent semitone (e.g., fleeting kan/drift)
        return 0.55
    if semi == 2:
        return 0.78
    return 1.0


def _weighted_edit_similarity(ref: tuple[str, ...], hyp: tuple[str, ...]) -> float:
    """Normalized similarity `[0..1]` between reference mukhda and candidate swara sequence."""
    m, n = len(ref), len(hyp)
    if m == 0 or n == 0:
        return 0.0
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = float(i)
    for j in range(1, n + 1):
        dp[0][j] = float(j)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub = dp[i - 1][j - 1] + _swara_cost(ref[i - 1], hyp[j - 1])
            # Slight discount on insertions so fleeting kan grace notes don't tank score
            ins = dp[i][j - 1] + 0.72
            dele = dp[i - 1][j] + 0.85
            dp[i][j] = min(sub, ins, dele)
    dist = dp[m][n]
    denom = max(float(m), float(n) * 0.85, 1.0)
    return max(0.0, min(1.0, 1.0 - dist / denom))


def _subsequence_edit_similarity(ref: tuple[str, ...], stream: tuple[str, ...]) -> tuple[float, int]:
    """Best suffix/subsequence alignment score of `ref` inside a longer streaming `stream`.

    Returns `(similarity [0..1], matched_start_idx)`.
    """
    m, n = len(ref), len(stream)
    if m == 0 or n == 0:
        return 0.0, 0
    # Free starting position along row 0 (subsequence match)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    start_idx = [[j for j in range(n + 1)] for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = float(i)
        start_idx[i][0] = 0
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub = dp[i - 1][j - 1] + _swara_cost(ref[i - 1], stream[j - 1])
            ins = dp[i][j - 1] + 0.70
            dele = dp[i - 1][j] + 0.85
            best = sub
            origin = start_idx[i - 1][j - 1]
            if ins < best:
                best = ins
                origin = start_idx[i][j - 1]
            if dele < best:
                best = dele
                origin = start_idx[i - 1][j]
            dp[i][j] = best
            start_idx[i][j] = origin
    best_j = min(range(1, n + 1), key=lambda j: dp[m][j])
    dist = dp[m][best_j]
    sim = max(0.0, min(1.0, 1.0 - dist / max(float(m), 1.0)))
    return sim, start_idx[m][best_j]


def _dtw_cents_similarity(ref: tuple[float, ...], hyp: tuple[float, ...]) -> float:
    """Normalized DTW similarity `[0..1]` between two relative-cents pitch contours.

    Uses soft Huber-like cents distance so vibrato / ±30¢ microtonal inflections stay
    high-scoring while wrong melodies drop cleanly.
    """
    m, n = len(ref), len(hyp)
    if m == 0 or n == 0:
        return 0.0
    inf = 1e12
    dp = [[inf] * (n + 1) for _ in range(m + 1)]
    steps = [[0] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            diff = abs(ref[i - 1] - hyp[j - 1])
            # Forgive tiny microtonal drift/vibrato up to ~20¢
            cost = max(0.0, diff - 20.0)
            # Also tolerate occasional octave-equivalent note placement softly?
            # Only penalize linearly beyond 400¢ so huge errors saturate gracefully
            cost = min(cost, 600.0)
            c_diag = dp[i - 1][j - 1]
            c_up = dp[i - 1][j]
            c_left = dp[i][j - 1]
            if c_diag <= c_up and c_diag <= c_left:
                dp[i][j] = c_diag + cost
                steps[i][j] = steps[i - 1][j - 1] + 1
            elif c_up <= c_left:
                dp[i][j] = c_up + cost + 8.0
                steps[i][j] = steps[i - 1][j] + 1
            else:
                dp[i][j] = c_left + cost + 8.0
                steps[i][j] = steps[i][j - 1] + 1

    mean_cost = dp[m][n] / max(steps[m][n], 1)
    # Exponential map: 0¢ avg excess error -> 1.0, 120¢ -> ~0.45, 250¢ -> ~0.19
    return float(math.exp(-mean_cost / 150.0))


@dataclass(frozen=True)
class MukhdaMatch:
    matched: bool
    confidence: float                # Combined [0..1] match score
    swara_similarity: float          # [0..1]
    contour_similarity: float        # [0..1]
    interval_similarity: float       # [0..1]
    duration_ratio: Optional[float]  # hyp_dur / ref_dur (1.0 = exact tempo match)
    matched_swaras: tuple[str, ...]
    timestamp_s: float
    is_exact: bool
    variation_notes: str             # Human-readable note on detected variation


class MukhdaRecognizer:
    """Recognizes a learned/manual mukhda in both phrase and streaming live contexts."""

    def __init__(
        self,
        profile: Optional[MukhdaProfile] = None,
        match_threshold: float = 0.68,
        adapt_threshold: float = 0.80,
        adapt_rate: float = 0.15,
        tuning: str = "just",
        cooldown_s: float = 1.2,
    ) -> None:
        self._profile = profile
        self.match_threshold = float(match_threshold)
        self.adapt_threshold = float(adapt_threshold)
        self.adapt_rate = float(max(0.0, min(0.5, adapt_rate)))
        self.tuning = tuning
        self.cooldown_s = float(max(0.2, cooldown_s))

        # Rolling streaming window of compressed voiced swaras + cents
        self._stream_swaras: deque[str] = deque(maxlen=28)
        self._stream_cents: deque[float] = deque(maxlen=96)
        self._stream_times: deque[float] = deque(maxlen=96)
        self._last_match_s: float = -1e9
        self._last_swara: Optional[str] = None
        self._last_swara_count: int = 0

    @property
    def profile(self) -> Optional[MukhdaProfile]:
        return self._profile

    def set_profile(self, profile: Optional[MukhdaProfile]) -> None:
        self._profile = profile
        self.reset_stream()

    def reset_stream(self) -> None:
        self._stream_swaras.clear()
        self._stream_cents.clear()
        self._stream_times.clear()
        self._last_swara = None
        self._last_swara_count = 0

    def _describe_variation(
        self,
        ref: MukhdaProfile,
        hyp_swaras: tuple[str, ...],
        swara_sim: float,
        dur_ratio: Optional[float],
    ) -> tuple[bool, str]:
        notes: list[str] = []
        exact = (hyp_swaras == ref.swara_sequence)
        if not exact:
            if len(hyp_swaras) > len(ref.swara_sequence):
                notes.append("extra ornament/kan note")
            elif len(hyp_swaras) < len(ref.swara_sequence):
                notes.append("brief note elision")
            elif swara_sim >= 0.72:
                notes.append("minor swara inflection")
        if dur_ratio is not None:
            if dur_ratio > 1.15:
                notes.append(f"slightly slower ({dur_ratio:.2f}x)")
            elif dur_ratio < 0.85:
                notes.append(f"slightly faster ({dur_ratio:.2f}x)")
        return (exact and not notes), (", ".join(notes) if notes else "exact match")

    def match_sequence(
        self,
        symbols: tuple[str, ...] | list[str],
        cents_contour: Optional[tuple[float, ...] | list[float]] = None,
        duration_s: Optional[float] = None,
        timestamp_s: float = 0.0,
        subsequence: bool = False,
        allow_adapt: bool = True,
    ) -> MukhdaMatch:
        """Compare a candidate swara sequence (and optional pitch contour) against the mukhda."""
        if self._profile is None:
            return MukhdaMatch(
                matched=False, confidence=0.0, swara_similarity=0.0,
                contour_similarity=0.0, interval_similarity=0.0,
                duration_ratio=None, matched_swaras=(), timestamp_s=timestamp_s,
                is_exact=False, variation_notes="no mukhda loaded",
            )

        ref = self._profile
        hyp = compress_swaras(symbols)
        if not hyp:
            return MukhdaMatch(
                matched=False, confidence=0.0, swara_similarity=0.0,
                contour_similarity=0.0, interval_similarity=0.0,
                duration_ratio=None, matched_swaras=(), timestamp_s=timestamp_s,
                is_exact=False, variation_notes="empty phrase",
            )

        if subsequence:
            swara_sim, start_i = _subsequence_edit_similarity(ref.swara_sequence, hyp)
            aligned_hyp = hyp[start_i:]
        else:
            swara_sim = _weighted_edit_similarity(ref.swara_sequence, hyp)
            aligned_hyp = hyp

        # Convert aligned symbols to cents when raw continuous contour isn't provided
        if cents_contour and len(cents_contour) >= 2:
            hyp_cents = tuple(float(c) for c in cents_contour)
        else:
            c_list: list[float] = []
            for s in aligned_hyp:
                try:
                    c_list.append(symbol_to_cents(s, tuning=self.tuning))
                except ValueError:
                    continue
            hyp_cents = tuple(c_list)

        contour_sim = _dtw_cents_similarity(ref.cents_sequence, hyp_cents) if hyp_cents else 0.0

        # Relative interval similarity (robust even under small global pitch drift)
        ref_int = ref.interval_deltas_cents
        hyp_int = tuple(hyp_cents[i] - hyp_cents[i - 1] for i in range(1, len(hyp_cents)))
        if ref_int and hyp_int:
            interval_sim = _dtw_cents_similarity(ref_int, hyp_int)
        elif not ref_int and not hyp_int:
            interval_sim = 1.0
        else:
            interval_sim = contour_sim

        # Weighted fusion: symbolic identity + DTW contour + interval invariance
        conf = 0.50 * swara_sim + 0.30 * contour_sim + 0.20 * interval_sim

        # Soft duration consistency check (don't penalize moderate rubato!)
        dur_ratio: Optional[float] = None
        if duration_s is not None and ref.duration_s > 0.1:
            dur_ratio = float(duration_s) / ref.duration_s
            if dur_ratio < 0.40 or dur_ratio > 2.6:
                conf *= 0.85

        matched = (
            conf >= self.match_threshold
            and swara_sim >= 0.55
            and len(aligned_hyp) >= max(2, len(ref.swara_sequence) - 2)
        )
        is_exact, var_notes = self._describe_variation(ref, aligned_hyp, swara_sim, dur_ratio)

        if matched and allow_adapt and conf >= self.adapt_threshold and duration_s is not None:
            self._adapt_template(aligned_hyp, hyp_cents, duration_s)

        return MukhdaMatch(
            matched=matched,
            confidence=round(conf, 3),
            swara_similarity=round(swara_sim, 3),
            contour_similarity=round(contour_sim, 3),
            interval_similarity=round(interval_sim, 3),
            duration_ratio=round(dur_ratio, 3) if dur_ratio is not None else None,
            matched_swaras=aligned_hyp,
            timestamp_s=timestamp_s,
            is_exact=is_exact,
            variation_notes=var_notes,
        )

    def match_phrase(
        self,
        phrase: VocalPhrase,
        trajectory_points: Optional[list[TrajectoryPoint]] = None,
        allow_adapt: bool = True,
    ) -> MukhdaMatch:
        """Match a completed `VocalPhrase` against the stored mukhda."""
        comp = filter_transient_swaras(phrase.swara_sequence, phrase.swara_dwell_ms, phrase.duration_s)
        cents_contour: Optional[list[float]] = None
        if trajectory_points:
            # Summarize unquantized median cents per cleaned swara if points are given
            vals: list[float] = []
            for sym in comp:
                m = [
                    float(pt.smoothed_cents_from_sa)
                    for pt in trajectory_points
                    if (
                        pt.voiced
                        and pt.display_symbol == sym
                        and pt.smoothed_cents_from_sa is not None
                        and phrase.start_s - 1e-3 <= pt.timestamp_s <= phrase.end_s + 1e-3
                    )
                ]
                if m:
                    m.sort()
                    vals.append(m[len(m) // 2])
            if len(vals) >= 2:
                cents_contour = vals

        return self.match_sequence(
            comp,
            cents_contour=cents_contour,
            duration_s=phrase.duration_s,
            timestamp_s=phrase.end_s,
            subsequence=True,
            allow_adapt=allow_adapt,
        )

    def update(self, point: TrajectoryPoint) -> Optional[MukhdaMatch]:
        """Streaming recognition: feed live `TrajectoryPoint` frames as the vocalist sings."""
        if self._profile is None or not point.voiced or not point.display_symbol:
            return None

        sym = point.display_symbol
        if sym == self._last_swara:
            self._last_swara_count += 1
        else:
            self._last_swara = sym
            self._last_swara_count = 1

        # Require 2 consecutive frames on a swara to suppress 1-frame transient glitches
        if self._last_swara_count == 2:
            if not self._stream_swaras or self._stream_swaras[-1] != sym:
                self._stream_swaras.append(sym)
                if point.smoothed_cents_from_sa is not None:
                    self._stream_cents.append(float(point.smoothed_cents_from_sa))
                    self._stream_times.append(point.timestamp_s)

        if len(self._stream_swaras) < max(2, len(self._profile.swara_sequence) - 1):
            return None
        if (point.timestamp_s - self._last_match_s) < self.cooldown_s:
            return None

        # Only trigger when the singer reaches the expected ending/Sam swara (or close neighbor)
        target_end = self._profile.end_swara
        if _swara_cost(sym, target_end) > 0.25:
            return None

        # Use recent window slightly wider than the mukhda length
        win_len = min(len(self._stream_swaras), len(self._profile.swara_sequence) + 4)
        tail_swaras = tuple(list(self._stream_swaras)[-win_len:])
        tail_cents = tuple(list(self._stream_cents)[-win_len:]) if len(self._stream_cents) >= win_len else None

        match = self.match_sequence(
            tail_swaras,
            cents_contour=tail_cents,
            duration_s=None,
            timestamp_s=point.timestamp_s,
            subsequence=True,
            allow_adapt=False,
        )
        if match.matched:
            self._last_match_s = point.timestamp_s
            return match
        return None

    def _adapt_template(
        self,
        hyp_swaras: tuple[str, ...],
        hyp_cents: tuple[float, ...],
        duration_s: float,
    ) -> None:
        """Gently blend high-confidence singer variations into duration & cents profile."""
        ref = self._profile
        if ref is None:
            return
        alpha = self.adapt_rate
        # Smooth duration to follow the singer's natural tempo across repetitions
        new_dur = (1.0 - alpha) * ref.duration_s + alpha * max(0.25, duration_s)
        ref.duration_s = round(new_dur, 3)

        # Blend cents only when lengths match (keeps swara anchor clean and prevents drift!)
        if len(hyp_cents) == len(ref.cents_sequence):
            blended: list[float] = []
            for rc, hc in zip(ref.cents_sequence, hyp_cents):
                # Cap single-update shift to ±35¢ so one off-key pass cannot corrupt the template
                delta = max(-35.0, min(35.0, hc - rc))
                blended.append(round(rc + alpha * delta, 2))
            ref.cents_sequence = tuple(blended)
        ref.learning_count += 1
