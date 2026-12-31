"""Real-time Hindustani classical ornament recognition on continuous pitch contours.

Detects ornaments strictly from continuous pitch-in-cents trajectories (never from
quantized note sequences alone):
- `meend`   : Smooth directional glide between swaras, recording all passed swaras.
- `kan`     : Brief grace-note / intermediate touch (e.g., Sa -> (Ga) -> Re or
              Sa -> (Re) -> Sa) where pitch briefly peaks toward a swara before
              settling on the destination note.
- `gamak`   : Rapid, deep pitch oscillation (>= 100c peak-to-peak, 3.5-10 Hz).
- `andolan` : Slow, gentle oscillation around a resting swara (0.8-3.2 Hz, 25-110c).
- `vibrato` : Fast, shallow periodic modulation (3.8-8.5 Hz, 15-90c).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np

from .swara import SwaraMapper

if TYPE_CHECKING:
    from pitch.trajectory import TrajectoryPoint

OrnamentKind = Literal["meend", "kan", "gamak", "andolan", "vibrato"]


@dataclass(frozen=True)
class OrnamentEvent:
    kind: OrnamentKind
    start_s: float
    end_s: float
    duration_ms: float
    from_swara: str
    touched_swara: Optional[str]          # For kan swara, e.g. "G" in Sa -> (Ga) -> Re
    to_swara: str
    passed_swaras: tuple[str, ...]        # Intermediate swaras crossed during a meend
    start_cents: float
    peak_cents: float
    end_cents: float
    excursion_cents: float                # Peak-to-peak or total span in cents
    rate_hz: Optional[float]              # Oscillation rate for gamak/andolan/vibrato
    confidence: float
    description: str


def _extract_turning_points(
    times: np.ndarray,
    cents: np.ndarray,
    min_prominence_cents: float,
) -> list[tuple[int, str]]:
    """Find alternating local maxima/minima exceeding `min_prominence_cents` (zigzag)."""
    n = cents.shape[0]
    if n < 3:
        return []

    extrema: list[tuple[int, str]] = []
    direction = 0  # +1 rising, -1 falling
    candidate_idx = 0

    for i in range(1, n):
        diff = float(cents[i] - cents[candidate_idx])
        if direction == 0:
            if abs(diff) >= min_prominence_cents:
                direction = 1 if diff > 0 else -1
                extrema.append((0, "min" if direction > 0 else "max"))
                candidate_idx = i
        elif direction == 1:
            if cents[i] >= cents[candidate_idx]:
                candidate_idx = i
            elif (cents[candidate_idx] - cents[i]) >= min_prominence_cents:
                extrema.append((candidate_idx, "max"))
                direction = -1
                candidate_idx = i
        else:
            if cents[i] <= cents[candidate_idx]:
                candidate_idx = i
            elif (cents[i] - cents[candidate_idx]) >= min_prominence_cents:
                extrema.append((candidate_idx, "min"))
                direction = 1
                candidate_idx = i

    if direction != 0:
        extrema.append((candidate_idx, "max" if direction > 0 else "min"))
    return extrema


class OrnamentRecognizer:
    """Detects meend, kan swara, gamak, andolan, and vibrato on continuous pitch streams."""

    def __init__(
        self,
        swara_mapper: Optional[SwaraMapper] = None,
        window_seconds: float = 1.6,
        max_recent_events: int = 32,
        eval_interval_s: float = 0.04,
    ) -> None:
        self.swara_mapper = swara_mapper or SwaraMapper(tuning="just")
        self.window_seconds = float(window_seconds)
        self.eval_interval_s = float(eval_interval_s)
        self._recent_events: deque[OrnamentEvent] = deque(maxlen=int(max_recent_events))
        self._last_eval_t: Optional[float] = None
        # Cooldown tracking per ornament kind so one continuous gesture isn't duplicated
        self._last_end_by_kind: dict[str, float] = {}

    @property
    def recent_events(self) -> list[OrnamentEvent]:
        return list(self._recent_events)

    def reset(self) -> None:
        self._recent_events.clear()
        self._last_eval_t = None
        self._last_end_by_kind.clear()

    def _cents_to_symbol(self, cents: float, sa_hz: float) -> str:
        hz = sa_hz * (2.0 ** (cents / 1200.0))
        return self.swara_mapper.map_frequency(hz, sa_hz).display_symbol

    def _collect_passed_swaras(
        self,
        cents: np.ndarray,
        sa_hz: float,
        start_sym: str,
        end_sym: str,
    ) -> tuple[str, ...]:
        seen: list[str] = []
        for c in cents:
            sym = self._cents_to_symbol(float(c), sa_hz)
            if sym not in (start_sym, end_sym) and (not seen or seen[-1] != sym):
                seen.append(sym)
        return tuple(seen)

    def _emit_if_new(self, event: OrnamentEvent) -> Optional[OrnamentEvent]:
        last_end = self._last_end_by_kind.get(event.kind, -1e9)
        # Require event to start near/after previous event of same kind (allow slight handoff)
        if event.start_s < last_end - 0.12:
            return None
        if event.end_s <= last_end + 0.05:
            return None
        self._last_end_by_kind[event.kind] = event.end_s
        self._recent_events.append(event)
        return event

    def _detect_oscillation(
        self,
        times: np.ndarray,
        cents: np.ndarray,
        sa_hz: float,
    ) -> Optional[OrnamentEvent]:
        """Classify sustained oscillation into gamak, vibrato, or andolan."""
        dur = float(times[-1] - times[0])
        if dur < 0.35:
            return None

        # Check peak-to-peak detrended range (remove gentle linear pitch drift)
        t_rel = times - times[0]
        slope, intercept = np.polyfit(t_rel, cents, 1)
        drift_total = abs(float(slope * dur))
        if drift_total > 120.0:
            return None

        detrended = cents - (slope * t_rel + intercept)
        p2p_total = float(np.percentile(detrended, 95) - np.percentile(detrended, 5))
        if p2p_total < 18.0:
            return None

        # Find alternating turning points; use sensitivity proportional to depth
        prom = max(12.0, min(40.0, p2p_total * 0.35))
        extrema = _extract_turning_points(times, detrended, min_prominence_cents=prom)
        # Need at least 4 extrema (>= ~1.5 full cycles) for oscillation
        if len(extrema) < 4:
            return None

        # Estimate fundamental oscillation rate from consecutive same-type extrema or half-periods
        ext_times = np.array([times[idx] for idx, _ in extrema], dtype=np.float64)
        half_periods = np.diff(ext_times)
        if half_periods.size == 0 or np.any(half_periods <= 0):
            return None
        median_half_p = float(np.median(half_periods))
        if median_half_p <= 1e-4:
            return None
        rate_hz = 1.0 / (2.0 * median_half_p)

        # Estimate peak-to-peak excursion strictly from extrema amplitudes
        ext_vals = np.array([detrended[idx] for idx, _ in extrema], dtype=np.float64)
        amp_p2p = float(np.median(np.abs(np.diff(ext_vals))))

        # Regularity check: reject erratic random jumping
        cv_half = float(np.std(half_periods) / max(np.mean(half_periods), 1e-6))
        if cv_half > 0.55:
            return None

        # Classify strictly by Hindustani rate x depth signature
        kind: Optional[OrnamentKind] = None
        if 3.2 <= rate_hz <= 10.5 and amp_p2p >= 100.0:
            kind = "gamak"
        elif 0.7 <= rate_hz <= 3.2 and 25.0 <= amp_p2p <= 130.0:
            kind = "andolan"
        elif 3.6 <= rate_hz <= 9.0 and 15.0 <= amp_p2p < 100.0:
            kind = "vibrato"

        if kind is None:
            return None

        mean_c = float(np.mean(cents))
        base_sym = self._cents_to_symbol(mean_c, sa_hz)
        conf = float(np.clip(0.95 - 0.5 * cv_half, 0.5, 0.96))
        start_s = float(ext_times[0])
        end_s = float(ext_times[-1])
        return OrnamentEvent(
            kind=kind,
            start_s=start_s,
            end_s=end_s,
            duration_ms=(end_s - start_s) * 1000.0,
            from_swara=base_sym,
            touched_swara=None,
            to_swara=base_sym,
            passed_swaras=(),
            start_cents=float(cents[0]),
            peak_cents=float(np.max(cents)),
            end_cents=float(cents[-1]),
            excursion_cents=amp_p2p,
            rate_hz=rate_hz,
            confidence=conf,
            description=f"{kind.capitalize()} on {base_sym} ({rate_hz:.1f} Hz, {amp_p2p:.0f}c p2p)",
        )

    def _detect_kan(
        self,
        times: np.ndarray,
        cents: np.ndarray,
        sa_hz: float,
    ) -> Optional[OrnamentEvent]:
        """Detect brief grace-note touch (e.g., Sa -> (Ga) -> Re or Sa -> (Re) -> Sa)."""
        dur = float(times[-1] - times[0])
        if dur < 0.25:
            return None

        extrema = _extract_turning_points(times, cents, min_prominence_cents=55.0)
        if len(extrema) < 3:
            return None

        # Inspect 3-point turns (start -> peak -> settle)
        dt_med = float(np.median(np.diff(times))) if times.shape[0] > 1 else 0.0058
        speeds = np.abs(np.diff(cents)) / np.maximum(np.diff(times), 1e-5)

        for j in range(len(extrema) - 2):
            i0, t0 = extrema[j]
            i1, t1 = extrema[j + 1]
            i2, t2 = extrema[j + 2]
            if not ((t0 == "min" and t1 == "max" and t2 == "min") or (t0 == "max" and t1 == "min" and t2 == "max")):
                continue

            # Walk forward from peak (i1) to find where the pitch actually lands/settles
            # rather than drifting to the end of a long sustained anchor note.
            settle_idx = i2
            for k in range(i1 + 2, min(i2 + 1, speeds.shape[0] - 2)):
                if float(np.median(speeds[k : k + 3])) < 80.0:
                    settle_idx = k
                    break

            c0, c1, c2 = float(cents[i0]), float(cents[i1]), float(cents[settle_idx])
            leg1 = abs(c1 - c0)
            leg2 = abs(c2 - c1)
            # Peak must stand meaningfully above/below BOTH anchor notes
            if leg1 < 70.0 or leg2 < 55.0:
                continue

            # Ensure the destination anchor has settled for at least ~35 ms
            if (times[-1] - times[settle_idx]) < 0.035:
                continue
            leg_dir = 1.0 if c2 > c1 else -1.0
            tail = cents[settle_idx : min(cents.shape[0], settle_idx + 10)]
            if tail.shape[0] >= 3 and ((tail[-1] - c2) * leg_dir) > 25.0:
                continue

            # Measure briefness of the peak touch (within 40c of extremum)
            near_peak = np.abs(cents[i0 : settle_idx + 1] - c1) <= 40.0
            if not np.any(near_peak):
                continue
            peak_dwell_s = float(np.sum(near_peak)) * dt_med
            total_turn_s = float(times[settle_idx] - times[i0])

            # Kan swara is brief (not a sustained resting note)
            if not (0.015 <= peak_dwell_s <= 0.180 and total_turn_s <= 0.55):
                continue

            from_sym = self._cents_to_symbol(c0, sa_hz)
            touch_sym = self._cents_to_symbol(c1, sa_hz)
            to_sym = self._cents_to_symbol(c2, sa_hz)
            if touch_sym == from_sym or touch_sym == to_sym:
                continue

            conf = float(np.clip(min(leg1, leg2) / 140.0, 0.55, 0.95))
            return OrnamentEvent(
                kind="kan",
                start_s=float(times[i0]),
                end_s=float(times[settle_idx]),
                duration_ms=total_turn_s * 1000.0,
                from_swara=from_sym,
                touched_swara=touch_sym,
                to_swara=to_sym,
                passed_swaras=(touch_sym,),
                start_cents=c0,
                peak_cents=c1,
                end_cents=c2,
                excursion_cents=max(leg1, leg2),
                rate_hz=None,
                confidence=conf,
                description=f"Kan: {from_sym} -> ({touch_sym}) -> {to_sym} ({peak_dwell_s * 1000:.0f} ms touch)",
            )
        return None

    def _detect_meend(
        self,
        times: np.ndarray,
        cents: np.ndarray,
        sa_hz: float,
    ) -> Optional[OrnamentEvent]:
        """Detect smooth directional glide between distinct pitches (preserving passed swaras)."""
        n = cents.shape[0]
        if n < 12:
            return None

        # Slide backward to isolate the active monotonic glide segment
        diffs = np.diff(cents)
        total_dur = float(times[-1] - times[0])
        if total_dur < 0.12:
            return None

        # Find longest recent monotonic-enough sub-segment where pitch is actively moving
        speed = np.abs(diffs) / np.maximum(np.diff(times), 1e-5)
        moving = speed >= 80.0  # cents/s
        if not np.any(moving):
            return None

        idx_moving = np.flatnonzero(moving)
        i_start = int(idx_moving[0])
        i_end = int(idx_moving[-1]) + 1
        if i_end - i_start < 10:
            return None

        # Wait until the glide settles at the destination note before emitting
        # (prevents premature mid-glide emissions like S -> r on an S -> P meend)
        tail_count = cents.shape[0] - i_end
        if tail_count < 6:
            return None
        tail_speed = speed[i_end:]
        if tail_speed.size > 0 and float(np.median(tail_speed)) >= 65.0:
            return None

        seg_t = times[i_start : i_end + 1]
        seg_c = cents[i_start : i_end + 1]
        dur = float(seg_t[-1] - seg_t[0])
        net = float(seg_c[-1] - seg_c[0])
        span = abs(net)
        if dur < 0.10 or span < 85.0:
            return None

        path_len = float(np.sum(np.abs(np.diff(seg_c))))
        monotonicity = span / max(path_len, 1e-6)
        avg_speed = span / dur
        # Smooth glide: predominantly one direction, not an abrupt jump or oscillation
        if monotonicity < 0.78 or avg_speed > 2400.0 or avg_speed < 90.0:
            return None

        from_sym = self._cents_to_symbol(float(seg_c[0]), sa_hz)
        to_sym = self._cents_to_symbol(float(seg_c[-1]), sa_hz)
        if from_sym == to_sym:
            return None

        passed = self._collect_passed_swaras(seg_c, sa_hz, from_sym, to_sym)
        conf = float(np.clip(0.5 * monotonicity + 0.5 * min(1.0, span / 250.0), 0.55, 0.96))
        via = f" via {','.join(passed)}" if passed else ""
        return OrnamentEvent(
            kind="meend",
            start_s=float(seg_t[0]),
            end_s=float(seg_t[-1]),
            duration_ms=dur * 1000.0,
            from_swara=from_sym,
            touched_swara=None,
            to_swara=to_sym,
            passed_swaras=passed,
            start_cents=float(seg_c[0]),
            peak_cents=float(np.max(seg_c) if net >= 0 else np.min(seg_c)),
            end_cents=float(seg_c[-1]),
            excursion_cents=span,
            rate_hz=None,
            confidence=conf,
            description=f"Meend: {from_sym} -> {to_sym}{via} ({dur * 1000:.0f} ms, {span:.0f}c)",
        )

    def analyze_segment(self, points: list[TrajectoryPoint]) -> list[OrnamentEvent]:
        """Run all ornament detectors on a contiguous voiced `TrajectoryPoint` segment."""
        voiced = [p for p in points if p.voiced and p.smoothed_cents_from_sa is not None and p.sa_hz]
        if len(voiced) < 12:
            return []

        sa_hz = float(voiced[-1].sa_hz)  # type: ignore[arg-type]
        times = np.array([p.timestamp_s for p in voiced], dtype=np.float64)
        cents = np.array([p.smoothed_cents_from_sa for p in voiced], dtype=np.float64)

        events: list[OrnamentEvent] = []
        # Priority order: oscillation (gamak/andolan/vibrato) -> kan -> meend
        osc = self._detect_oscillation(times, cents, sa_hz)
        if osc is not None:
            emitted = self._emit_if_new(osc)
            if emitted is not None:
                events.append(emitted)
            # If this whole window is a strong oscillation, don't mislabel sub-swings as kan/meend
            return events

        kan = self._detect_kan(times, cents, sa_hz)
        if kan is not None:
            emitted = self._emit_if_new(kan)
            if emitted is not None:
                events.append(emitted)
            return events

        meend = self._detect_meend(times, cents, sa_hz)
        if meend is not None:
            emitted = self._emit_if_new(meend)
            if emitted is not None:
                events.append(emitted)
        return events

    def update(self, points: list[TrajectoryPoint], now_s: float) -> list[OrnamentEvent]:
        """Streaming entrypoint: evaluates recent contiguous voiced trajectory periodically."""
        if self._last_eval_t is not None and (now_s - self._last_eval_t) < self.eval_interval_s:
            return []
        self._last_eval_t = now_s

        # Take points inside window_seconds and keep only the latest contiguous voiced segment
        cutoff = now_s - self.window_seconds
        recent = [p for p in points if p.timestamp_s >= cutoff]
        if not recent:
            return []

        # Split at unvoiced gaps > 80 ms so ornaments never span across silences
        contig: list[TrajectoryPoint] = []
        last_v_t: Optional[float] = None
        for p in reversed(recent):
            if p.voiced and p.smoothed_cents_from_sa is not None and p.sa_hz is not None:
                if last_v_t is not None and (last_v_t - p.timestamp_s) > 0.08:
                    break
                contig.append(p)
                last_v_t = p.timestamp_s
            elif contig and last_v_t is not None and (last_v_t - p.timestamp_s) > 0.08:
                break
        contig.reverse()
        return self.analyze_segment(contig)
