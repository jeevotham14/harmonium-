"""Phase 5: High-level performance-state controller for vocalist/harmonium turn-taking.

Explicit performance states:
- `IDLE`            : No singing yet / extended silence.
- `SINGER_ACTIVE`   : Continuous singing -> AI harmonium follows vocalist.
- `BREATH_PAUSE`    : Short breathing gap -> AI holds gently (never interrupts).
- `PHRASE_END`      : Musical phrase ended; evaluating whether pause is a handoff.
- `AI_ACCOMPANYING` : Intentional accompaniment pause -> AI may improvise/respond.
- `SINGER_REENTRY`  : Expected vocalist re-entry imminent OR voiced re-entry confirmed
                      -> AI wraps up / yields smoothly back to `SINGER_ACTIVE`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional

from music.ornaments import OrnamentEvent
from pitch.trajectory import TrajectoryPoint
from .phrase_detector import VocalPhrase, VocalPhraseDetector

PerformanceState = Literal[
    "IDLE",
    "SINGER_ACTIVE",
    "BREATH_PAUSE",
    "PHRASE_END",
    "AI_ACCOMPANYING",
    "SINGER_REENTRY",
]


@dataclass(frozen=True)
class PerformanceSnapshot:
    state: PerformanceState
    previous_state: PerformanceState
    time_s: float
    silence_duration_s: float
    can_improvise: bool
    ai_start_ready_in_s: Optional[float]    # Estimated seconds until safe to improvise (0.0 if ready)
    reentry_probability: float              # [0..1] likelihood singer will resume shortly
    estimated_reentry_in_s: Optional[float] # Estimated seconds remaining in accompaniment window
    handoff_confidence: float
    active_swaras: tuple[str, ...]
    last_phrase: Optional[VocalPhrase]
    phrase_count: int


@dataclass(frozen=True)
class StateTransition:
    timestamp_s: float
    from_state: PerformanceState
    to_state: PerformanceState
    reason: str
    phrase: Optional[VocalPhrase] = None


class PerformanceStateController:
    """Coordinates vocal phrase/pause detection and adaptive turn-taking timing."""

    def __init__(
        self,
        phrase_detector: Optional[VocalPhraseDetector] = None,
        default_accompaniment_window_s: float = 3.2,
        reentry_warning_s: float = 0.65,
        idle_timeout_s: float = 12.0,
        max_transitions: int = 128,
    ) -> None:
        self.phrase_detector = phrase_detector or VocalPhraseDetector()
        self.default_accompaniment_window_s = float(max(1.0, default_accompaniment_window_s))
        self.reentry_warning_s = float(max(0.1, reentry_warning_s))
        self.idle_timeout_s = float(max(4.0, idle_timeout_s))

        self._state: PerformanceState = "IDLE"
        self._prev_state: PerformanceState = "IDLE"
        self._last_state_change_s: float = 0.0
        self._handoff_entered_s: Optional[float] = None
        self._past_pause_durations: deque[float] = deque(maxlen=12)
        self._last_handoff_start_s: Optional[float] = None
        self._transitions: deque[StateTransition] = deque(maxlen=int(max_transitions))

    @property
    def state(self) -> PerformanceState:
        return self._state

    @property
    def transitions(self) -> list[StateTransition]:
        return list(self._transitions)

    def reset(self) -> None:
        self.phrase_detector.reset()
        self._state = "IDLE"
        self._prev_state = "IDLE"
        self._last_state_change_s = 0.0
        self._handoff_entered_s = None
        self._past_pause_durations.clear()
        self._last_handoff_start_s = None
        self._transitions.clear()

    def _expected_pause_window_s(self) -> float:
        """Estimate typical accompaniment pause length from observed vocalist turns."""
        if len(self._past_pause_durations) >= 2:
            vals = sorted(self._past_pause_durations)
            med = vals[len(vals) // 2]
            return max(1.4, min(10.0, med))
        return self.default_accompaniment_window_s

    def _transition(
        self,
        new_state: PerformanceState,
        timestamp_s: float,
        reason: str,
        phrase: Optional[VocalPhrase] = None,
    ) -> Optional[StateTransition]:
        if new_state == self._state:
            return None
        tr = StateTransition(
            timestamp_s=timestamp_s,
            from_state=self._state,
            to_state=new_state,
            reason=reason,
            phrase=phrase,
        )
        self._prev_state = self._state
        self._state = new_state
        self._last_state_change_s = timestamp_s
        self._transitions.append(tr)
        return tr

    def update(
        self,
        point: TrajectoryPoint,
        new_ornaments: Optional[list[OrnamentEvent]] = None,
    ) -> tuple[PerformanceSnapshot, Optional[StateTransition]]:
        now_s = point.timestamp_s
        p_state, done_phrase = self.phrase_detector.update(point, new_ornaments)
        tr: Optional[StateTransition] = None

        # Compute timing estimates
        ai_start_in_s: Optional[float] = None
        est_reentry_in_s: Optional[float] = None
        reentry_prob = 0.0

        # Track vocalist actually returning during a pause/accompaniment window
        if p_state.vocalist_state == "singing":
            if self._state in ("AI_ACCOMPANYING", "PHRASE_END", "SINGER_REENTRY"):
                if self._last_handoff_start_s is not None:
                    observed_pause = now_s - self._last_handoff_start_s
                    if 1.0 <= observed_pause <= 15.0:
                        self._past_pause_durations.append(observed_pause)
                self._handoff_entered_s = None
                self._last_handoff_start_s = None
                # Brief explicit SINGER_REENTRY bridge if returning from AI_ACCOMPANYING
                if self._state == "AI_ACCOMPANYING":
                    tr = self._transition("SINGER_REENTRY", now_s, "vocalist_resumed_singing")
                else:
                    tr = self._transition("SINGER_ACTIVE", now_s, "reentry_confirmed")
            elif self._state in ("IDLE", "BREATH_PAUSE"):
                tr = self._transition("SINGER_ACTIVE", now_s, "continuous_singing")
            else:
                # Stay in SINGER_ACTIVE
                self._state = "SINGER_ACTIVE"
            reentry_prob = 1.0
        elif p_state.vocalist_state == "breathing":
            if self._state == "SINGER_ACTIVE":
                tr = self._transition("BREATH_PAUSE", now_s, "short_breath_gap")
            target = self.phrase_detector.handoff_resolved_s
            ai_start_in_s = max(0.0, target - p_state.silence_duration_s)
            reentry_prob = 0.85
        elif p_state.harmonium_role == "holding" and p_state.pause_kind == "phrase_end":
            if self._state in ("SINGER_ACTIVE", "BREATH_PAUSE"):
                tr = self._transition("PHRASE_END", now_s, "phrase_boundary_detected")
            target = self.phrase_detector.handoff_resolved_s
            ai_start_in_s = max(0.0, target - p_state.silence_duration_s)
            reentry_prob = 0.45
        elif p_state.harmonium_role == "handoff_ready":
            if self._handoff_entered_s is None:
                self._handoff_entered_s = now_s
                self._last_handoff_start_s = now_s - p_state.silence_duration_s
            elapsed_ai = now_s - self._handoff_entered_s
            total_win = self._expected_pause_window_s()
            remaining = max(0.0, total_win - elapsed_ai)
            est_reentry_in_s = remaining
            ai_start_in_s = 0.0

            if elapsed_ai >= self.idle_timeout_s:
                tr = self._transition("IDLE", now_s, "extended_silence_timeout")
                reentry_prob = 0.05
            elif remaining <= self.reentry_warning_s:
                if self._state != "SINGER_REENTRY":
                    tr = self._transition("SINGER_REENTRY", now_s, "expected_reentry_window")
                reentry_prob = min(0.95, 0.65 + 0.30 * (1.0 - remaining / max(self.reentry_warning_s, 1e-3)))
            else:
                if self._state != "AI_ACCOMPANYING":
                    tr = self._transition(
                        "AI_ACCOMPANYING",
                        now_s,
                        "intentional_handoff_confirmed",
                        phrase=done_phrase,
                    )
                reentry_prob = max(0.10, min(0.65, 1.0 - (remaining / max(total_win, 1e-3))))

        snap = PerformanceSnapshot(
            state=self._state,
            previous_state=self._prev_state,
            time_s=now_s,
            silence_duration_s=p_state.silence_duration_s,
            can_improvise=(self._state == "AI_ACCOMPANYING"),
            ai_start_ready_in_s=ai_start_in_s,
            reentry_probability=round(reentry_prob, 3),
            estimated_reentry_in_s=round(est_reentry_in_s, 2) if est_reentry_in_s is not None else None,
            handoff_confidence=p_state.handoff_confidence,
            active_swaras=p_state.active_swara_sequence,
            last_phrase=p_state.last_phrase,
            phrase_count=p_state.phrase_count,
        )
        return snap, tr
