"""Phase 5: Musical vocal phrase detection and context-aware pause / handoff recognition.

Distinguishes breathing, natural phrase endings, and intentional accompaniment handoffs
using *musical context* rather than a dumb silence timer alone:
- `breath`: brief mid-phrase silence (< breath_max_s, or fast unresolved cut) -> keep following.
- `phrase_end`: moderate cadence silence after a complete melodic phrase.
- `handoff`: intentional pause where the vocalist yields to the harmonium accompanist,
  scored from silence duration, phrase completeness, resolved ending swara (e.g., Sa/Pa/Ma),
  and low trailing pitch velocity.

Resuming singing requires a short sustained voiced confirmation (`resume_confirm_s`) so
stray mic bumps, coughs, or tabla bleed do not spuriously cancel a handoff.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional

from music.ornaments import OrnamentEvent
from pitch.trajectory import TrajectoryPoint

VocalistState = Literal["resting", "singing", "breathing", "paused"]
HarmoniumRole = Literal["idle", "following", "holding", "handoff_ready"]
PauseKind = Literal["none", "breath", "phrase_end", "handoff"]

_DEFAULT_NYASA_SWARAS = frozenset({"S", "P", "m", "M"})


def _base_swara(symbol: Optional[str]) -> str:
    """Strip saptak markers ('.' / \"'\") to inspect base swara identity."""
    if not symbol:
        return ""
    return symbol.replace(".", "").replace("'", "")


@dataclass(frozen=True)
class VocalPhrase:
    """Completed vocal phrase summary retained for Phase 6 improvisation & Phase 9 mukhda."""

    phrase_id: int
    start_s: float
    end_s: float
    duration_s: float
    swara_sequence: tuple[str, ...]
    start_swara: str
    end_swara: str
    min_cents: float
    max_cents: float
    swara_dwell_ms: dict[str, float]
    end_cents_from_sa: Optional[float]
    end_deviation_cents: Optional[float]
    end_velocity_cents_per_s: float
    ended_on_nyasa: bool
    ornaments: tuple[OrnamentEvent, ...]
    pause_kind_after: PauseKind
    handoff_confidence: float


@dataclass(frozen=True)
class PhraseDetectorState:
    vocalist_state: VocalistState
    harmonium_role: HarmoniumRole
    pause_kind: PauseKind
    silence_duration_s: float
    active_phrase_duration_s: float
    active_swara_sequence: tuple[str, ...]
    handoff_confidence: float
    phrase_count: int
    last_phrase: Optional[VocalPhrase]


class VocalPhraseDetector:
    """Real-time contextual phrase boundary and pause/handoff state machine."""

    def __init__(
        self,
        breath_max_s: float = 0.50,
        phrase_end_min_s: float = 0.55,
        handoff_resolved_s: float = 0.90,
        handoff_unresolved_s: float = 1.65,
        min_phrase_duration_s: float = 0.40,
        resume_confirm_s: float = 0.04,
        nyasa_velocity_max_c_s: float = 220.0,
        nyasa_swaras: frozenset[str] = _DEFAULT_NYASA_SWARAS,
        max_phrase_history: int = 24,
        hop_seconds: float = 256 / 44100.0,
    ) -> None:
        self.breath_max_s = float(breath_max_s)
        self.phrase_end_min_s = float(phrase_end_min_s)
        self.handoff_resolved_s = float(handoff_resolved_s)
        self.handoff_unresolved_s = float(handoff_unresolved_s)
        self.min_phrase_duration_s = float(min_phrase_duration_s)
        self.resume_confirm_s = float(resume_confirm_s)
        self.nyasa_velocity_max_c_s = float(nyasa_velocity_max_c_s)
        self.nyasa_swaras = nyasa_swaras
        self.hop_seconds = float(max(hop_seconds, 1e-4))

        self._history: deque[VocalPhrase] = deque(maxlen=int(max_phrase_history))
        self._phrase_counter = 0

        # Live state
        self._vocalist_state: VocalistState = "resting"
        self._harmonium_role: HarmoniumRole = "idle"
        self._pause_kind: PauseKind = "none"
        self._handoff_confidence: float = 0.0

        # Phrase accumulation
        self._in_phrase = False
        self._phrase_start_s = 0.0
        self._last_voiced_s: Optional[float] = None
        self._resume_voiced_start_s: Optional[float] = None
        self._phrase_swaras: list[str] = []
        self._phrase_dwell: dict[str, float] = {}
        self._phrase_ornaments: list[OrnamentEvent] = []
        self._phrase_min_c = 1e9
        self._phrase_max_c = -1e9
        self._last_voiced_pt: Optional[TrajectoryPoint] = None
        self._tail_velocities: deque[float] = deque(maxlen=12)
        self._pending_handoff_emitted = False
        self._pending_phrase_end_emitted = False
        self._last_completed: Optional[VocalPhrase] = None

    @property
    def history(self) -> list[VocalPhrase]:
        return list(self._history)

    @property
    def current(self) -> PhraseDetectorState:
        return self._build_state(0.0 if self._last_voiced_s is None else self._last_voiced_s)

    def reset(self) -> None:
        self._history.clear()
        self._phrase_counter = 0
        self._vocalist_state = "resting"
        self._harmonium_role = "idle"
        self._pause_kind = "none"
        self._handoff_confidence = 0.0
        self._clear_active_phrase()
        self._last_voiced_s = None
        self._resume_voiced_start_s = None
        self._last_completed = None

    def _clear_active_phrase(self) -> None:
        self._in_phrase = False
        self._phrase_start_s = 0.0
        self._phrase_swaras.clear()
        self._phrase_dwell.clear()
        self._phrase_ornaments.clear()
        self._phrase_min_c = 1e9
        self._phrase_max_c = -1e9
        self._last_voiced_pt = None
        self._tail_velocities.clear()
        self._pending_handoff_emitted = False
        self._pending_phrase_end_emitted = False

    def _add_point_to_phrase(self, pt: TrajectoryPoint) -> None:
        sym = pt.display_symbol or ""
        if sym:
            if not self._phrase_swaras or self._phrase_swaras[-1] != sym:
                self._phrase_swaras.append(sym)
            self._phrase_dwell[sym] = self._phrase_dwell.get(sym, 0.0) + self.hop_seconds * 1000.0
        if pt.smoothed_cents_from_sa is not None:
            self._phrase_min_c = min(self._phrase_min_c, pt.smoothed_cents_from_sa)
            self._phrase_max_c = max(self._phrase_max_c, pt.smoothed_cents_from_sa)
        self._tail_velocities.append(abs(pt.velocity_cents_per_s))
        self._last_voiced_pt = pt

    def _assess_resolution(self) -> tuple[bool, float, float]:
        """Return `(ended_on_nyasa, end_velocity_c_s, resolution_score [0..1])`.

        Uses the median velocity of the trailing ~120 ms (excluding any single fading-edge
        outlier) so natural vocal fade-outs or consonant tails do not falsely mark a
        resolved phrase as mid-glide.
        """
        if self._tail_velocities:
            vals = sorted(self._tail_velocities)
            # Exclude the single extreme tail value if we have enough samples
            if len(vals) >= 5:
                vals = vals[:-1]
            end_vel = float(vals[len(vals) // 2])
        else:
            end_vel = 0.0
        last_sym = self._phrase_swaras[-1] if self._phrase_swaras else ""
        base_end = _base_swara(last_sym)

        is_nyasa_swara = base_end in self.nyasa_swaras
        is_stable_end = end_vel <= self.nyasa_velocity_max_c_s

        # Check if the ending swara had significant dwell (>= 120 ms)
        end_dwell_ms = self._phrase_dwell.get(last_sym, 0.0)
        settled_dwell = end_dwell_ms >= 120.0

        ended_on_nyasa = is_nyasa_swara and is_stable_end
        score = 0.0
        if is_nyasa_swara:
            score += 0.45 if base_end == "S" else (0.38 if base_end == "P" else 0.28)
        if is_stable_end:
            score += 0.30
        elif end_vel < 450.0:
            score += 0.12
        if settled_dwell:
            score += 0.25
        return ended_on_nyasa, end_vel, min(1.0, score)

    def _compute_handoff_confidence(self, silence_s: float) -> tuple[PauseKind, float]:
        if not self._in_phrase or self._last_voiced_s is None:
            return "none", 0.0

        phrase_dur = max(0.0, self._last_voiced_s - self._phrase_start_s)
        if phrase_dur < self.min_phrase_duration_s:
            # Very short vocal blip — treat as breath / noise until long silence
            if silence_s >= self.handoff_unresolved_s:
                return "handoff", 0.45
            return "breath", 0.05

        ended_on_nyasa, _, res_score = self._assess_resolution()
        target_handoff_s = (
            self.handoff_resolved_s
            if ended_on_nyasa
            else self.handoff_unresolved_s - 0.35 * res_score
        )
        # Completeness factor (phrases >= 1.2s feel musically ready for handoff)
        completeness = min(1.0, phrase_dur / 1.4)
        silence_factor = min(1.0, max(0.0, (silence_s - 0.25) / max(0.3, target_handoff_s - 0.25)))
        conf = max(0.0, min(1.0, 0.50 * silence_factor + 0.30 * res_score + 0.20 * completeness))

        if silence_s >= target_handoff_s and conf >= 0.62:
            return "handoff", conf
        if silence_s >= self.phrase_end_min_s:
            return "phrase_end", conf
        if silence_s >= 0.08:
            return "breath", conf
        return "none", 0.0

    def _finalize_phrase(self, pause_kind: PauseKind, handoff_conf: float) -> VocalPhrase:
        assert self._last_voiced_s is not None
        ended_on_nyasa, end_vel, _ = self._assess_resolution()
        self._phrase_counter += 1
        end_pt = self._last_voiced_pt
        phrase = VocalPhrase(
            phrase_id=self._phrase_counter,
            start_s=self._phrase_start_s,
            end_s=self._last_voiced_s,
            duration_s=max(0.0, self._last_voiced_s - self._phrase_start_s),
            swara_sequence=tuple(self._phrase_swaras),
            start_swara=self._phrase_swaras[0] if self._phrase_swaras else "",
            end_swara=self._phrase_swaras[-1] if self._phrase_swaras else "",
            min_cents=self._phrase_min_c if self._phrase_min_c < 1e8 else 0.0,
            max_cents=self._phrase_max_c if self._phrase_max_c > -1e8 else 0.0,
            swara_dwell_ms={k: round(v, 1) for k, v in self._phrase_dwell.items()},
            end_cents_from_sa=end_pt.smoothed_cents_from_sa if end_pt else None,
            end_deviation_cents=end_pt.deviation_cents if end_pt else None,
            end_velocity_cents_per_s=round(end_vel, 1),
            ended_on_nyasa=ended_on_nyasa,
            ornaments=tuple(self._phrase_ornaments),
            pause_kind_after=pause_kind,
            handoff_confidence=round(handoff_conf, 3),
        )
        self._history.append(phrase)
        self._last_completed = phrase
        return phrase

    def _build_state(self, now_s: float) -> PhraseDetectorState:
        silence_s = (
            max(0.0, now_s - self._last_voiced_s)
            if (self._last_voiced_s is not None and self._vocalist_state != "singing")
            else 0.0
        )
        active_dur = (
            max(0.0, (self._last_voiced_s or now_s) - self._phrase_start_s)
            if self._in_phrase
            else 0.0
        )
        return PhraseDetectorState(
            vocalist_state=self._vocalist_state,
            harmonium_role=self._harmonium_role,
            pause_kind=self._pause_kind,
            silence_duration_s=silence_s,
            active_phrase_duration_s=active_dur,
            active_swara_sequence=tuple(self._phrase_swaras),
            handoff_confidence=self._handoff_confidence,
            phrase_count=self._phrase_counter,
            last_phrase=self._last_completed,
        )

    def update(
        self,
        point: TrajectoryPoint,
        new_ornaments: Optional[list[OrnamentEvent]] = None,
    ) -> tuple[PhraseDetectorState, Optional[VocalPhrase]]:
        """Process one `TrajectoryPoint`.

        Returns `(state, completed_phrase)` where `completed_phrase` is non-None on the
        exact frame a phrase transitions into `phrase_end` or `handoff`.
        """
        now_s = point.timestamp_s
        completed: Optional[VocalPhrase] = None

        if point.voiced and point.smoothed_f0_hz > 25.0:
            if not self._in_phrase:
                # Starting a brand-new phrase: require sustained voicing if returning from handoff/resting
                if self._resume_voiced_start_s is None:
                    self._resume_voiced_start_s = now_s
                if (now_s - self._resume_voiced_start_s) >= self.resume_confirm_s:
                    self._in_phrase = True
                    self._phrase_start_s = self._resume_voiced_start_s
                    self._resume_voiced_start_s = None
                    self._vocalist_state = "singing"
                    self._harmonium_role = "following"
                    self._pause_kind = "none"
                    self._handoff_confidence = 0.0
                    self._pending_handoff_emitted = False
                    self._pending_phrase_end_emitted = False
                    self._add_point_to_phrase(point)
                    if new_ornaments:
                        self._phrase_ornaments.extend(new_ornaments)
                    self._last_voiced_s = now_s
            else:
                # Continuing current phrase (or returning quickly from a short breath!)
                self._resume_voiced_start_s = None
                self._vocalist_state = "singing"
                self._harmonium_role = "following"
                self._pause_kind = "none"
                self._handoff_confidence = 0.0
                self._add_point_to_phrase(point)
                if new_ornaments:
                    self._phrase_ornaments.extend(new_ornaments)
                self._last_voiced_s = now_s
            return self._build_state(now_s), None

        # Unvoiced frame
        self._resume_voiced_start_s = None
        if not self._in_phrase or self._last_voiced_s is None:
            return self._build_state(now_s), None

        silence_s = max(0.0, now_s - self._last_voiced_s)
        pause_kind, conf = self._compute_handoff_confidence(silence_s)
        self._pause_kind = pause_kind
        self._handoff_confidence = conf

        if pause_kind == "handoff":
            self._vocalist_state = "paused"
            self._harmonium_role = "handoff_ready"
            if not self._pending_handoff_emitted:
                completed = self._finalize_phrase("handoff", conf)
                self._pending_handoff_emitted = True
                # Archive & close phrase so the vocalist's re-entry starts a clean new phrase
                self._clear_active_phrase()
        elif pause_kind == "phrase_end":
            self._vocalist_state = "paused"
            self._harmonium_role = "holding"
            if not self._pending_phrase_end_emitted and silence_s >= max(self.breath_max_s + 0.15, self.phrase_end_min_s):
                # Record tentative phrase_end snapshot without clearing yet (may still escalate to handoff!)
                self._pending_phrase_end_emitted = True
        elif pause_kind == "breath":
            self._vocalist_state = "breathing"
            self._harmonium_role = "holding"

        return self._build_state(now_s), completed
