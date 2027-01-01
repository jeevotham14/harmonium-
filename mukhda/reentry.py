"""Vocalist re-entry prediction combining taal cycle, mukhda pickup, and pause history.

Predicts *when* the vocalist will resume singing the mukhda after an AI accompaniment
turn so the harmonium can:
1. Size its raga improvisation cleanly inside the available rhythmic space.
2. Trigger its mathematically exact tihai early enough to land precisely on **Sam**.
3. Prepare to yield cleanly at the singer's pickup beat without playing over them.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional

from rhythm.taal_tracker import TaalState
from .profile import MukhdaProfile

ReentryStrategy = Literal[
    "taal_pickup_locked",
    "taal_sam_locked",
    "pause_history",
    "vocal_onset",
    "default_window",
]


@dataclass(frozen=True)
class ReentryPrediction:
    expected_reentry_in_s: Optional[float]  # Seconds until vocalist is expected to start singing
    expected_sam_in_s: Optional[float]      # Seconds until Sam (matra 1)
    expected_reentry_matra: Optional[int]   # 1..N matra where vocalist is expected to re-enter
    ai_available_s: Optional[float]         # Safe time budget for AI improvisation before tihai
    should_start_tihai: bool                # True when remaining space fits the tihai into Sam
    should_yield_now: bool                  # True when singer re-entry is imminent or active
    confidence: float                       # [0..1]
    strategy: ReentryStrategy


class ReentryPredictor:
    """Predicts expected vocalist re-entry timing and coordinates the AI tihai window."""

    def __init__(
        self,
        default_window_s: float = 5.0,
        yield_lead_s: float = 0.12,
        min_tihai_beats: float = 3.0,
        max_tihai_beats: float = 12.0,
        min_sam_confidence: float = 0.25,
    ) -> None:
        self.default_window_s = float(max(1.5, default_window_s))
        self.yield_lead_s = float(max(0.02, yield_lead_s))
        self.min_tihai_beats = float(max(2.0, min_tihai_beats))
        self.max_tihai_beats = float(max(self.min_tihai_beats, max_tihai_beats))
        self.min_sam_confidence = float(min_sam_confidence)

        self._observed_pauses_s: deque[float] = deque(maxlen=12)

    def record_observed_pause(self, duration_s: float) -> None:
        """Record an actual singer pause length to adapt when taal is unlocked."""
        if 1.0 <= duration_s <= 24.0:
            self._observed_pauses_s.append(float(duration_s))

    def reset(self) -> None:
        self._observed_pauses_s.clear()

    def _median_pause_s(self) -> Optional[float]:
        if len(self._observed_pauses_s) < 1:
            return None
        vals = sorted(self._observed_pauses_s)
        return vals[len(vals) // 2]

    def predict(
        self,
        now_s: float,
        pause_elapsed_s: float,
        singer_voiced: bool = False,
        mukhda: Optional[MukhdaProfile] = None,
        taal_state: Optional[TaalState] = None,
        preferred_tihai_beats: float = 8.0,
    ) -> ReentryPrediction:
        """Compute live re-entry prediction and tihai handoff readiness."""
        # Immediate hard yield if the vocalist is actively singing right now
        if singer_voiced:
            sam_in_s = (
                taal_state.time_to_next_sam_s
                if (taal_state and taal_state.locked)
                else None
            )
            return ReentryPrediction(
                expected_reentry_in_s=0.0,
                expected_sam_in_s=sam_in_s,
                expected_reentry_matra=(taal_state.current_matra if (taal_state and taal_state.locked) else None),
                ai_available_s=0.0,
                should_start_tihai=False,
                should_yield_now=True,
                confidence=1.0,
                strategy="vocal_onset",
            )

        # Case 1: Live tabla/taal is locked with usable Sam alignment
        if (
            taal_state is not None
            and taal_state.locked
            and taal_state.estimated_bpm is not None
            and taal_state.time_to_next_sam_s is not None
            and taal_state.sam_confidence >= self.min_sam_confidence
        ):
            beat_s = 60.0 / taal_state.estimated_bpm
            n_matras = taal_state.num_matras
            cycle_s = n_matras * beat_s

            sam_in_s = float(taal_state.time_to_next_sam_s)
            # If Sam is too close (< 2 beats) for a musical response, target the next cycle's Sam
            if sam_in_s < 2.0 * beat_s:
                sam_in_s += cycle_s

            pickup_beats = float(mukhda.pickup_matras) if mukhda is not None else 0.0
            pickup_beats = max(0.0, min(pickup_beats, n_matras - 1.0))

            if pickup_beats > 0.25:
                reentry_in_s = sam_in_s - pickup_beats * beat_s
                if reentry_in_s <= 0.15:
                    # Singer's pickup is imminent in the current cycle -> target next cycle
                    reentry_in_s += cycle_s
                    sam_in_s += cycle_s
                pickup_int = int(round(pickup_beats))
                reentry_matra = ((n_matras - pickup_int) % n_matras) + 1
                strategy: ReentryStrategy = "taal_pickup_locked"
                conf = min(0.95, 0.50 + 0.45 * taal_state.sam_confidence)
            else:
                reentry_in_s = sam_in_s
                reentry_matra = 1
                strategy = "taal_sam_locked"
                conf = min(0.92, 0.45 + 0.45 * taal_state.sam_confidence)

            rem_beats_to_sam = sam_in_s / beat_s
            target_tihai_beats = min(self.max_tihai_beats, max(self.min_tihai_beats, preferred_tihai_beats))
            tihai_window_s = target_tihai_beats * beat_s
            ai_avail_s = max(0.0, sam_in_s - tihai_window_s)
            should_tihai = self.min_tihai_beats <= rem_beats_to_sam <= (target_tihai_beats + 0.5)
            should_yield = reentry_in_s <= self.yield_lead_s

            return ReentryPrediction(
                expected_reentry_in_s=round(reentry_in_s, 3),
                expected_sam_in_s=round(sam_in_s, 3),
                expected_reentry_matra=reentry_matra,
                ai_available_s=round(ai_avail_s, 3),
                should_start_tihai=should_tihai,
                should_yield_now=should_yield,
                confidence=round(conf, 3),
                strategy=strategy,
            )

        # Case 2: Taal not locked — adapt from observed vocalist pause history or default window
        med_pause = self._median_pause_s()
        if med_pause is not None:
            total_win = med_pause
            strategy = "pause_history"
            conf = min(0.75, 0.40 + 0.08 * len(self._observed_pauses_s))
        else:
            total_win = self.default_window_s
            strategy = "default_window"
            conf = 0.35

        reentry_in_s = max(0.0, total_win - pause_elapsed_s)
        ai_avail_s = max(0.0, reentry_in_s - 0.8)
        should_yield = reentry_in_s <= self.yield_lead_s
        return ReentryPrediction(
            expected_reentry_in_s=round(reentry_in_s, 3),
            expected_sam_in_s=None,
            expected_reentry_matra=None,
            ai_available_s=round(ai_avail_s, 3),
            should_start_tihai=False,
            should_yield_now=should_yield,
            confidence=round(conf, 3),
            strategy=strategy,
        )
