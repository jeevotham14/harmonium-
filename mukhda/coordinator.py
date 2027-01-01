"""End-to-end Hindustani accompaniment flow coordinator (Phase 9).

Executes the complete classical performance loop without arbitrary delays:

    Mukhda -> Vocal pause -> AI improvisation -> Tihai -> Sam -> Singer resumes mukhda

Guarantees:
- Never plays over the vocalist when they re-enter: confirmed vocal onset immediately
  cancels any remaining improvisation or tihai notes and issues `all_notes_off()`.
- Coordinates the tihai ending precisely with **Sam** (matra 1) using `TihaiGenerator`
  and `TihaiScheduler`, adapting automatically to live tabla tempo changes.
- Tracks exact overlap telemetry (`last_overlap_ms`) honestly.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional

from accompaniment.state_controller import PerformanceSnapshot
from pitch.trajectory import TrajectoryPoint
from raga.improviser import HarmoniumNoteEvent, ImprovisedPhrase, RagaImproviser
from rhythm.taal_tracker import TaalState
from tihai.generator import TihaiGenerator, TihaiPlan
from tihai.scheduler import ScheduledTihaiEvent, TihaiScheduler, TihaiSchedulerState
from .profile import MukhdaProfile
from .recognizer import MukhdaMatch, MukhdaRecognizer
from .reentry import ReentryPrediction, ReentryPredictor

FlowStage = Literal[
    "LISTENING",
    "MUKHDA_DETECTED",
    "VOCAL_PAUSE",
    "AI_IMPROVISING",
    "AI_TIHAI",
    "SAM_LANDING",
    "SINGER_MUKHDA_RESUME",
]


@dataclass(frozen=True)
class CoordinatorEvent:
    timestamp_s: float
    stage: FlowStage
    kind: str                  # e.g. 'mukhda_match', 'improv_start', 'tihai_start', 'sam_reached', 'yield_to_singer'
    detail: str


@dataclass(frozen=True)
class CoordinatorSnapshot:
    stage: FlowStage
    mukhda_loaded: bool
    mukhda_summary: str
    last_match: Optional[MukhdaMatch]
    reentry: Optional[ReentryPrediction]
    active_improv: Optional[ImprovisedPhrase]
    active_tihai: Optional[TihaiPlan]
    tihai_state: TihaiSchedulerState
    ai_note_playing: bool
    last_overlap_ms: float
    cycles_completed: int
    last_event: Optional[CoordinatorEvent]


class PerformanceCoordinator:
    """High-level coordinator uniting Mukhda, Improvisation, Tihai, Taal, and Harmonium."""

    def __init__(
        self,
        raga_key: str = "yaman",
        taal_key: str = "teentaal",
        tuning: str = "just",
        mukhda: Optional[MukhdaProfile] = None,
        fallback_bpm: float = 110.0,
        min_improv_window_s: float = 1.2,
        tihai_preferred_beats: float = 8.0,
        seed: Optional[int] = None,
        max_events: int = 128,
        reentry_confirm_s: float = 0.035,
    ) -> None:
        self.raga_key = raga_key
        self.taal_key = taal_key
        self.tuning = tuning
        self.fallback_bpm = float(fallback_bpm)
        self.min_improv_window_s = float(min_improv_window_s)
        self.tihai_preferred_beats = float(tihai_preferred_beats)
        self.reentry_confirm_s = float(max(0.0, reentry_confirm_s))

        self.recognizer = MukhdaRecognizer(profile=mukhda, tuning=tuning)
        self.reentry_predictor = ReentryPredictor()
        self.improviser = RagaImproviser(raga=raga_key, tuning=tuning, seed=seed)
        self.tihai_generator = TihaiGenerator(raga=raga_key, taal=taal_key, tuning=tuning)
        self.tihai_scheduler = TihaiScheduler()

        self._stage: FlowStage = "LISTENING"
        self._last_match: Optional[MukhdaMatch] = None
        self._last_reentry: Optional[ReentryPrediction] = None
        self._active_improv: Optional[ImprovisedPhrase] = None
        self._improv_schedule: list[tuple[float, float, HarmoniumNoteEvent]] = []
        self._active_key_id: Optional[int] = None
        self._active_tihai: Optional[TihaiPlan] = None
        self._ai_active_note_end_s: float = 0.0
        self._last_handoff_start_s: Optional[float] = None
        self._mukhda_seen_before_pause: bool = False
        self._sam_reached_s: Optional[float] = None
        self._last_overlap_ms: float = 0.0
        self._cycles_completed: int = 0
        self._voiced_onset_s: Optional[float] = None
        self._events: deque[CoordinatorEvent] = deque(maxlen=int(max_events))

    @property
    def stage(self) -> FlowStage:
        return self._stage

    @property
    def events(self) -> list[CoordinatorEvent]:
        return list(self._events)

    @property
    def mukhda(self) -> Optional[MukhdaProfile]:
        return self.recognizer.profile

    def set_mukhda(self, profile: Optional[MukhdaProfile]) -> None:
        self.recognizer.set_profile(profile)
        self._mukhda_seen_before_pause = False

    def reset(self) -> None:
        self.recognizer.reset_stream()
        self.reentry_predictor.reset()
        self.tihai_scheduler.cancel("reset")
        self._stage = "LISTENING"
        self._last_match = None
        self._last_reentry = None
        self._active_improv = None
        self._improv_schedule.clear()
        self._active_key_id = None
        self._active_tihai = None
        self._ai_active_note_end_s = 0.0
        self._last_handoff_start_s = None
        self._mukhda_seen_before_pause = False
        self._sam_reached_s = None
        self._last_overlap_ms = 0.0
        self._cycles_completed = 0
        self._voiced_onset_s = None
        self._events.clear()

    def _emit(self, timestamp_s: float, kind: str, detail: str) -> CoordinatorEvent:
        ev = CoordinatorEvent(timestamp_s=round(timestamp_s, 4), stage=self._stage, kind=kind, detail=detail)
        self._events.append(ev)
        return ev

    def _silence_ai_now(self, engine, now_s: float, reason: str) -> bool:
        """Immediately stop any active improvisation or tihai playback so AI never talks over singer."""
        was_playing = (
            self._active_key_id is not None
            or self._stage in ("AI_IMPROVISING", "AI_TIHAI")
            or self.tihai_scheduler.state.status in ("SCHEDULED", "PLAYING", "ADAPTED")
        )
        if was_playing:
            # Honest overlap measurement: elapsed time from raw vocal onset to AI cutoff
            if (
                self._active_key_id is not None
                and self._ai_active_note_end_s > now_s
                and self._voiced_onset_s is not None
            ):
                self._last_overlap_ms = round(max(0.0, (now_s - self._voiced_onset_s) * 1000.0), 2)
            else:
                self._last_overlap_ms = 0.0
        self._improv_schedule.clear()
        self._active_improv = None
        if self.tihai_scheduler.state.status in ("SCHEDULED", "PLAYING", "ADAPTED"):
            self.tihai_scheduler.cancel(reason)
        if engine is not None:
            if self._active_key_id is not None:
                engine.note_off(self._active_key_id)
            if hasattr(engine, "all_notes_off"):
                engine.all_notes_off()
        self._active_key_id = None
        self._ai_active_note_end_s = 0.0
        return was_playing

    def _plan_and_start_improv(
        self,
        now_s: float,
        window_s: float,
        sa_hz: float,
        perf_snap: Optional[PerformanceSnapshot],
    ) -> None:
        preceding = perf_snap.last_phrase if perf_snap is not None else None
        phrase = self.improviser.generate_response(
            preceding_phrase=preceding,
            window_s=max(self.min_improv_window_s, window_s),
            sa_hz=sa_hz,
        )
        self._active_improv = phrase
        self._improv_schedule = [
            (now_s + ev.start_s, now_s + ev.start_s + ev.duration_s, ev)
            for ev in phrase.events
        ]
        self._stage = "AI_IMPROVISING"
        self._emit(
            now_s,
            "improv_start",
            f"{phrase.strategy}: {' '.join(phrase.symbols)} ({phrase.total_duration_s:.2f}s)",
        )

    def _plan_and_start_tihai(
        self,
        now_s: float,
        sa_hz: float,
        taal_state: Optional[TaalState],
        engine,
    ) -> TihaiPlan:
        # Stop any lingering improvisation key cleanly before Rep 1 of the tihai
        self._improv_schedule.clear()
        self._active_improv = None
        if engine is not None and self._active_key_id is not None:
            engine.note_off(self._active_key_id)
            self._active_key_id = None

        if taal_state is not None and taal_state.locked and taal_state.estimated_bpm is not None:
            bpm = float(taal_state.estimated_bpm)
            start_matra = int(taal_state.current_matra)
            # If current beat is already mostly elapsed, begin squarely on the upcoming matra
            if taal_state.beat_phase > 0.35:
                start_matra = (start_matra % taal_state.num_matras) + 1
                beat_wait_s = (1.0 - taal_state.beat_phase) * (60.0 / bpm)
            else:
                beat_wait_s = 0.0
        else:
            bpm = self.fallback_bpm
            start_matra = 9  # Clean 8-beat Teentaal tihai into Sam
            beat_wait_s = 0.0

        plan = self.tihai_generator.generate(
            start_matra=start_matra,
            bpm=bpm,
            sa_hz=sa_hz,
        )
        self._active_tihai = plan
        self.tihai_scheduler.schedule(plan, start_time_s=now_s + beat_wait_s, bpm=bpm)
        self._stage = "AI_TIHAI"
        self._emit(
            now_s,
            "tihai_start",
            f"{plan.format_notation()} | matra={plan.start_matra} -> Sam in {plan.total_duration_s + beat_wait_s:.2f}s",
        )
        return plan

    def _drive_improv_audio(self, now_s: float, engine) -> None:
        if not self._improv_schedule:
            return
        desired = next(
            (ev for s, e, ev in self._improv_schedule if s <= now_s < e),
            None,
        )
        desired_key = desired.key_id if desired is not None else None
        if desired_key != self._active_key_id:
            if engine is not None and self._active_key_id is not None:
                engine.note_off(self._active_key_id)
            if desired is not None:
                if engine is not None:
                    engine.note_on(desired.key_id, velocity=desired.velocity, freq_hz_override=desired.freq_hz)
                self._active_key_id = desired.key_id
                self._ai_active_note_end_s = max(
                    e for s, e, ev in self._improv_schedule if ev is desired
                )
            else:
                self._active_key_id = None
                self._ai_active_note_end_s = 0.0

    def _drive_tihai_audio(self, now_s: float, engine, taal_state: Optional[TaalState]) -> Optional[CoordinatorEvent]:
        if taal_state is not None and taal_state.locked:
            self.tihai_scheduler.sync_with_taal(taal_state, now_s)

        due: list[ScheduledTihaiEvent] = self.tihai_scheduler.poll(now_s)
        ev_out: Optional[CoordinatorEvent] = None
        for sched_ev in due:
            n = sched_ev.note
            if engine is not None:
                if self._active_key_id is not None:
                    engine.note_off(self._active_key_id)
                engine.note_on(n.key_id, velocity=n.velocity, freq_hz_override=n.freq_hz)
            self._active_key_id = n.key_id
            self._ai_active_note_end_s = sched_ev.onset_s + sched_ev.duration_s
            if sched_ev.is_final_sam:
                self._stage = "SAM_LANDING"
                self._sam_reached_s = now_s
                ev_out = self._emit(now_s, "sam_reached", f"Tihai landed on Sam ({n.symbol})")

        # Release the final Sam note cleanly once its scheduled duration finishes
        if (
            self._stage == "SAM_LANDING"
            and self._active_key_id is not None
            and now_s >= self._ai_active_note_end_s
        ):
            if engine is not None:
                engine.note_off(self._active_key_id)
            self._active_key_id = None
            self._ai_active_note_end_s = 0.0

        return ev_out

    def update(
        self,
        now_s: float,
        point: Optional[TrajectoryPoint],
        perf_snap: Optional[PerformanceSnapshot] = None,
        taal_state: Optional[TaalState] = None,
        sa_hz: Optional[float] = None,
        engine=None,
    ) -> tuple[CoordinatorSnapshot, list[CoordinatorEvent]]:
        """Advance the complete Phase 9 accompaniment flow for one control tick."""
        new_events: list[CoordinatorEvent] = []
        use_sa_hz = float(sa_hz if (sa_hz is not None and sa_hz > 25.0) else 196.04)

        # 1. Confirm live voiced onset cleanly (avoids 1-frame noise bumps)
        raw_voiced = bool(point is not None and point.voiced and point.smoothed_f0_hz > 25.0)
        if raw_voiced:
            if self._voiced_onset_s is None:
                self._voiced_onset_s = now_s
            singer_voiced = (now_s - self._voiced_onset_s) >= self.reentry_confirm_s
        else:
            self._voiced_onset_s = None
            singer_voiced = False

        # 2. Streaming mukhda recognition while vocalist sings
        if point is not None and raw_voiced:
            match = self.recognizer.update(point)
            if match is not None and match.matched:
                self._last_match = match
                if self._stage in ("SAM_LANDING", "SINGER_MUKHDA_RESUME", "AI_IMPROVISING", "AI_TIHAI"):
                    # Full cycle completed back into the resumed mukhda!
                    self._silence_ai_now(engine, now_s, "mukhda_resumed")
                    self._cycles_completed += 1
                    self._stage = "SINGER_MUKHDA_RESUME"
                    new_events.append(
                        self._emit(
                            now_s,
                            "mukhda_resumed",
                            f"cycle #{self._cycles_completed}: {' '.join(match.matched_swaras)} "
                            f"(conf={match.confidence * 100:.0f}%, {match.variation_notes})",
                        )
                    )
                else:
                    self._mukhda_seen_before_pause = True
                    self._stage = "MUKHDA_DETECTED"
                    new_events.append(
                        self._emit(
                            now_s,
                            "mukhda_match",
                            f"{' '.join(match.matched_swaras)} "
                            f"(conf={match.confidence * 100:.0f}%, {match.variation_notes})",
                        )
                    )

        # 3. Also match completed phrase on handoff if not already matched streaming
        if perf_snap is not None and perf_snap.last_phrase is not None and self.mukhda is not None:
            if self._stage == "LISTENING" and perf_snap.state == "AI_ACCOMPANYING":
                pm = self.recognizer.match_phrase(perf_snap.last_phrase, allow_adapt=True)
                if pm.matched:
                    self._last_match = pm
                    self._mukhda_seen_before_pause = True
                    new_events.append(
                        self._emit(
                            now_s,
                            "mukhda_match",
                            f"phrase #{perf_snap.last_phrase.phrase_id}: "
                            f"{' '.join(pm.matched_swaras)} ({pm.confidence * 100:.0f}%)",
                        )
                    )

        # 4. Priority safety rule: NEVER play over the vocalist on confirmed re-entry!
        if singer_voiced and self._stage in ("AI_IMPROVISING", "AI_TIHAI", "SAM_LANDING"):
            stopped = self._silence_ai_now(engine, now_s, "vocalist_reentry")
            if self._last_handoff_start_s is not None:
                self.reentry_predictor.record_observed_pause(now_s - self._last_handoff_start_s)
                self._last_handoff_start_s = None
            self._stage = "SINGER_MUKHDA_RESUME"
            if stopped:
                new_events.append(
                    self._emit(
                        now_s,
                        "yield_to_singer",
                        f"AI yielded immediately on vocalist re-entry (overlap={self._last_overlap_ms:.1f}ms)",
                    )
                )

        # 5. Compute re-entry prediction
        pause_elapsed_s = (
            max(0.0, now_s - self._last_handoff_start_s)
            if self._last_handoff_start_s is not None
            else (perf_snap.silence_duration_s if perf_snap is not None else 0.0)
        )
        reentry = self.reentry_predictor.predict(
            now_s=now_s,
            pause_elapsed_s=pause_elapsed_s,
            singer_voiced=singer_voiced,
            mukhda=self.mukhda,
            taal_state=taal_state,
            preferred_tihai_beats=self.tihai_preferred_beats,
        )
        self._last_reentry = reentry

        # Record handoff start time whenever AI_ACCOMPANYING begins (even if we entered
        # VOCAL_PAUSE earlier via BREATH_PAUSE / PHRASE_END).
        if perf_snap is not None and perf_snap.can_improvise and not singer_voiced and self._last_handoff_start_s is None:
            self._last_handoff_start_s = now_s - perf_snap.silence_duration_s

        # 6. Main stage progression
        # When live tabla/taal is locked with Sam confidence, do NOT let Phase 5's blind
        # 3.2s fallback timer (`SINGER_REENTRY`) prematurely cancel the tihai window before Sam.
        taal_window_open = bool(
            taal_state is not None
            and taal_state.locked
            and taal_state.sam_confidence >= 0.25
            and not singer_voiced
            and self._last_handoff_start_s is not None
            and (now_s - self._last_handoff_start_s) < 16.0
        )
        is_handoff = bool(
            (not singer_voiced)
            and perf_snap is not None
            and (
                perf_snap.can_improvise
                or (taal_window_open and perf_snap.state in ("AI_ACCOMPANYING", "SINGER_REENTRY"))
            )
        )
        if self._stage in ("LISTENING", "MUKHDA_DETECTED", "SINGER_MUKHDA_RESUME"):
            if perf_snap is not None and perf_snap.state in ("BREATH_PAUSE", "PHRASE_END"):
                self._stage = "VOCAL_PAUSE"
            elif is_handoff:
                self._last_handoff_start_s = now_s - perf_snap.silence_duration_s
                self._stage = "VOCAL_PAUSE"
                new_events.append(self._emit(now_s, "vocal_pause", "handoff pause confirmed"))

        if self._stage == "VOCAL_PAUSE":
            if singer_voiced:
                self._stage = "LISTENING"
                self._last_handoff_start_s = None
            elif is_handoff:
                # Decide whether we have room for improvisation before tihai, or jump straight to tihai
                if reentry.should_start_tihai:
                    self._plan_and_start_tihai(now_s, use_sa_hz, taal_state, engine)
                    new_events.append(self._events[-1])
                elif (reentry.ai_available_s is None) or (reentry.ai_available_s >= self.min_improv_window_s):
                    win_s = reentry.ai_available_s if reentry.ai_available_s is not None else 3.0
                    self._plan_and_start_improv(now_s, min(win_s, 4.0), use_sa_hz, perf_snap)
                    new_events.append(self._events[-1])
                else:
                    # Wait briefly or launch tihai directly
                    self._plan_and_start_tihai(now_s, use_sa_hz, taal_state, engine)
                    new_events.append(self._events[-1])

        elif self._stage == "AI_IMPROVISING":
            # Stop improvisation cleanly before vocalist's pickup or when tihai window opens
            improv_done = (not self._improv_schedule) or (now_s >= self._improv_schedule[-1][1])
            if reentry.should_start_tihai:
                self._plan_and_start_tihai(now_s, use_sa_hz, taal_state, engine)
                new_events.append(self._events[-1])
            elif improv_done:
                if taal_state is not None and taal_state.locked and taal_state.sam_confidence >= 0.25:
                    # Wait cleanly until the exact tihai window opens rather than launching a 15-beat tihai early
                    self._silence_ai_now(engine, now_s, "improv_complete_waiting_tihai")
                    self._stage = "VOCAL_PAUSE"
                elif reentry.expected_reentry_in_s is None or reentry.expected_reentry_in_s >= 2.2:
                    self._plan_and_start_tihai(now_s, use_sa_hz, taal_state, engine)
                    new_events.append(self._events[-1])
                else:
                    self._silence_ai_now(engine, now_s, "improv_complete")
                    self._stage = "VOCAL_PAUSE"
            else:
                self._drive_improv_audio(now_s, engine)

        elif self._stage == "AI_TIHAI":
            sam_ev = self._drive_tihai_audio(now_s, engine, taal_state)
            if sam_ev is not None:
                new_events.append(sam_ev)
            elif self.tihai_scheduler.state.status == "CANCELLED":
                reason = self.tihai_scheduler.state.cancel_reason or "tihai_cancelled"
                self._silence_ai_now(engine, now_s, reason)
                new_events.append(self._emit(now_s, "tihai_cancelled", reason))
                self._stage = "VOCAL_PAUSE"

        elif self._stage == "SAM_LANDING":
            self._drive_tihai_audio(now_s, engine, taal_state)
            # If singer hasn't re-entered within 2.5s after Sam, quietly return to listening
            if self._sam_reached_s is not None and (now_s - self._sam_reached_s) > 2.5:
                self._silence_ai_now(engine, now_s, "post_sam_idle")
                self._stage = "LISTENING"

        elif self._stage == "SINGER_MUKHDA_RESUME":
            # Once the resumed mukhda ends and enters a quiet pause, be ready for the next cycle
            if perf_snap is not None and perf_snap.state in ("IDLE", "PHRASE_END"):
                self._stage = "VOCAL_PAUSE" if perf_snap.state == "PHRASE_END" else "LISTENING"

        mukhda_summary = (
            f"{' '.join(self.mukhda.swara_sequence)} (Sam={self.mukhda.sam_swara}, pickup={self.mukhda.pickup_matras:g}b)"
            if self.mukhda is not None
            else "none"
        )
        snap = CoordinatorSnapshot(
            stage=self._stage,
            mukhda_loaded=(self.mukhda is not None),
            mukhda_summary=mukhda_summary,
            last_match=self._last_match,
            reentry=self._last_reentry,
            active_improv=self._active_improv,
            active_tihai=self._active_tihai,
            tihai_state=self.tihai_scheduler.state,
            ai_note_playing=(self._active_key_id is not None),
            last_overlap_ms=self._last_overlap_ms,
            cycles_completed=self._cycles_completed,
            last_event=(self._events[-1] if self._events else None),
        )
        return snap, new_events
