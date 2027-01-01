"""Non-blocking mathematical tihai scheduler with live tempo adaptation & cancellation.

Never uses arbitrary sleep delays: every note onset is derived directly from exact
beat offsets and the live tabla tempo / Sam target time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from rhythm.taal_tracker import TaalState
from .generator import TihaiNote, TihaiPlan

TihaiStatus = Literal["IDLE", "SCHEDULED", "PLAYING", "ADAPTED", "COMPLETED", "CANCELLED"]


@dataclass(frozen=True)
class ScheduledTihaiEvent:
    note: TihaiNote
    onset_s: float
    duration_s: float
    is_final_sam: bool


@dataclass(frozen=True)
class TihaiSchedulerState:
    status: TihaiStatus
    plan: Optional[TihaiPlan]
    current_bpm: float
    target_sam_time_s: Optional[float]
    notes_emitted: int
    total_notes: int
    adapt_count: int
    cancel_reason: Optional[str]


class TihaiScheduler:
    """Schedules, adapts to tempo changes, and cancels tihai plans in real time."""

    def __init__(
        self,
        adapt_bpm_threshold: float = 1.5,
        cancel_bpm_jump_ratio: float = 0.30,
        min_sam_confidence: float = 0.25,
    ) -> None:
        self.adapt_bpm_threshold = float(adapt_bpm_threshold)
        self.cancel_bpm_jump_ratio = float(cancel_bpm_jump_ratio)
        self.min_sam_confidence = float(min_sam_confidence)

        self._plan: Optional[TihaiPlan] = None
        self._status: TihaiStatus = "IDLE"
        self._start_time_s: float = 0.0
        self._current_bpm: float = 0.0
        self._target_sam_time_s: Optional[float] = None
        self._schedule: list[ScheduledTihaiEvent] = []
        self._next_idx: int = 0
        self._adapt_count: int = 0
        self._cancel_reason: Optional[str] = None

    @property
    def state(self) -> TihaiSchedulerState:
        return TihaiSchedulerState(
            status=self._status,
            plan=self._plan,
            current_bpm=self._current_bpm,
            target_sam_time_s=self._target_sam_time_s,
            notes_emitted=self._next_idx,
            total_notes=len(self._schedule),
            adapt_count=self._adapt_count,
            cancel_reason=self._cancel_reason,
        )

    def _compute_schedule(self, plan: TihaiPlan, start_time_s: float, bpm: float) -> list[ScheduledTihaiEvent]:
        beat_s = 60.0 / bpm
        events: list[ScheduledTihaiEvent] = []
        for note in plan.notes:
            onset_s = start_time_s + note.beat_offset * beat_s
            dur_s = note.duration_matras * beat_s
            events.append(
                ScheduledTihaiEvent(
                    note=note,
                    onset_s=onset_s,
                    duration_s=dur_s,
                    is_final_sam=note.is_final_sam,
                )
            )
        return events

    def schedule(self, plan: TihaiPlan, start_time_s: float, bpm: Optional[float] = None) -> TihaiSchedulerState:
        use_bpm = float(bpm if bpm is not None else plan.bpm)
        if use_bpm <= 0.0:
            raise ValueError(f"bpm must be positive, got {use_bpm}")
        self._plan = plan
        self._start_time_s = float(start_time_s)
        self._current_bpm = use_bpm
        self._schedule = self._compute_schedule(plan, self._start_time_s, use_bpm)
        self._target_sam_time_s = self._schedule[-1].onset_s if self._schedule else None
        self._next_idx = 0
        self._adapt_count = 0
        self._cancel_reason = None
        self._status = "SCHEDULED"
        return self.state

    def cancel(self, reason: str = "cancelled") -> TihaiSchedulerState:
        if self._status in ("SCHEDULED", "PLAYING", "ADAPTED"):
            self._status = "CANCELLED"
            self._cancel_reason = reason
        return self.state

    def adapt_tempo(
        self,
        new_bpm: float,
        now_s: float,
        live_target_sam_time_s: Optional[float] = None,
    ) -> bool:
        """Rescale remaining unplayed notes so the final Sam landing stays locked to the live tempo.

        Returns `True` if adapted, `False` if ignored or cancelled due to extreme tempo jump.
        """
        if self._plan is None or self._status not in ("SCHEDULED", "PLAYING", "ADAPTED"):
            return False
        if new_bpm <= 0.0:
            self.cancel("invalid_tempo")
            return False

        jump_ratio = abs(new_bpm - self._current_bpm) / max(self._current_bpm, 1e-6)
        if jump_ratio > self.cancel_bpm_jump_ratio:
            self.cancel(f"extreme_tempo_jump:{jump_ratio * 100:.0f}%")
            return False

        if abs(new_bpm - self._current_bpm) < self.adapt_bpm_threshold and live_target_sam_time_s is None:
            return False

        # Anchor remaining notes proportionally so the final note hits the EXACT live Sam!
        old_target = self._target_sam_time_s
        if live_target_sam_time_s is not None and live_target_sam_time_s > now_s:
            cand_target = float(live_target_sam_time_s)
            # Ignore abrupt cycle-wrap jump when we are within 0.25s of landing on the current Sam
            if (
                old_target is not None
                and (old_target - now_s) <= 0.25
                and (cand_target - old_target) > 1.0
            ):
                return False
            new_target = cand_target
        else:
            # Extrapolate remaining beats at the new BPM from current elapsed beat position
            elapsed_beats = (now_s - self._start_time_s) * (self._current_bpm / 60.0)
            rem_beats = max(0.0, self._plan.span_matras - elapsed_beats)
            new_target = now_s + rem_beats * (60.0 / new_bpm)

        # Skip redundant micro-adjustments when BPM and Sam target haven't meaningfully shifted
        if (
            old_target is not None
            and abs(new_bpm - self._current_bpm) < self.adapt_bpm_threshold
            and abs(new_target - old_target) < 0.020
        ):
            return False

        # Compute updated beat duration for remaining events
        if self._next_idx < len(self._schedule) and old_target is not None:
            first_rem_beat = self._plan.notes[self._next_idx].beat_offset
            rem_beat_span = self._plan.span_matras - first_rem_beat
            if rem_beat_span < 1e-3:
                # Only the final Sam note remains — snap its onset directly without dividing by 0
                ev_last = self._schedule[self._next_idx]
                self._schedule[self._next_idx] = ScheduledTihaiEvent(
                    note=ev_last.note,
                    onset_s=new_target,
                    duration_s=ev_last.duration_s,
                    is_final_sam=ev_last.is_final_sam,
                )
                self._target_sam_time_s = new_target
            else:
                first_rem_time = self._schedule[self._next_idx].onset_s
                anchor_time = max(now_s, min(first_rem_time, new_target))
                new_beat_s = (new_target - anchor_time) / rem_beat_span
                if new_beat_s <= 0.02:
                    self.cancel("missed_sam_window")
                    return False
                for idx in range(self._next_idx, len(self._schedule)):
                    n = self._plan.notes[idx]
                    onset_s = anchor_time + (n.beat_offset - first_rem_beat) * new_beat_s
                    dur_s = n.duration_matras * new_beat_s
                    self._schedule[idx] = ScheduledTihaiEvent(
                        note=n,
                        onset_s=onset_s,
                        duration_s=dur_s,
                        is_final_sam=n.is_final_sam,
                    )
                self._target_sam_time_s = self._schedule[-1].onset_s
        else:
            self._target_sam_time_s = new_target

        self._current_bpm = float(new_bpm)
        self._adapt_count += 1
        self._status = "ADAPTED"
        return True

    def sync_with_taal(self, taal_state: TaalState, now_s: float) -> bool:
        """Adapt or cancel automatically based on the live `TaalTracker` snapshot."""
        if self._status not in ("SCHEDULED", "PLAYING", "ADAPTED"):
            return False
        if not taal_state.locked or taal_state.estimated_bpm is None:
            self.cancel("tabla_tempo_lost")
            return False
        if taal_state.sam_confidence < self.min_sam_confidence:
            self.cancel("sam_alignment_lost")
            return False
        live_sam = (
            now_s + taal_state.time_to_next_sam_s
            if taal_state.time_to_next_sam_s is not None
            else None
        )
        return self.adapt_tempo(taal_state.estimated_bpm, now_s, live_target_sam_time_s=live_sam)

    def poll(self, now_s: float) -> list[ScheduledTihaiEvent]:
        """Return all scheduled note events whose exact onset time is <= `now_s`."""
        if self._status not in ("SCHEDULED", "PLAYING", "ADAPTED"):
            return []

        due: list[ScheduledTihaiEvent] = []
        while self._next_idx < len(self._schedule) and self._schedule[self._next_idx].onset_s <= now_s:
            ev = self._schedule[self._next_idx]
            due.append(ev)
            self._next_idx += 1
            if ev.is_final_sam:
                self._status = "COMPLETED"
            elif self._status == "SCHEDULED":
                self._status = "PLAYING"
        return due
