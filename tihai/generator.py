"""Exact mathematical Hindustani tihai generator respecting raga and taal.

Exact Sam-synchronization equation:
Let a melodic *palla* (repeated 3 times) have `k` notes at rate `subdiv` notes/matra
(so each note occupies `d = 1 / subdiv` matras; `P_full = k * d`, landing note = `d`).
With two equal rests (dam) of `D >= 0` matras between repetitions, the exact span
from the onset of repetition 1 to the **onset** of the final landing note of
repetition 3 (which MUST strike on **Sam**) is:

    S = 3 * P_full + 2 * D - d

Solving for the exact dam:

    D = (S - 3 * P_full + d) / 2

If `D` cannot be non-negative on a musical grid within the current cycle's remaining
beats, the generator automatically targets the following Sam (`S += num_matras`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from raga.raga_definition import (
    RagaDefinition,
    get_raga,
    strip_saptak,
    symbol_to_hz,
    symbol_to_key_id,
)
from raga.validator import RagaValidator, ValidationResult
from rhythm.taal import TaalDefinition, get_taal


# Idiomatic raga-specific tihai palla libraries (ending strictly on Sa or S')
_TIHAI_PALLAS: dict[str, tuple[tuple[str, ...], ...]] = {
    "yaman": (
        (".N", "R", "S"),
        ("G", "R", "S"),
        ("M", "G", "R", "S"),
        ("P", "M", "G", "R", "S"),
        (".N", "R", "G", "R", "S"),
        ("D", "N", "S'"),
        ("N", "D", "P", "M", "G", "R", "S"),
        ("G", "M", "D", "N", "S'"),
        ("R", "G", "M", "P", "M", "G", "R", "S"),
        ("M", "D", "N", "S'"),
        ("G", "R", ".N", "R", "S"),
    ),
    "bhairav": (
        ("r", "S"),
        ("m", "G", "r", "S"),
        ("G", "m", "r", "S"),
        ("P", "m", "G", "r", "S"),
        ("d", "N", "S'"),
        ("N", "d", "P", "m", "G", "r", "S"),
        (".d", ".N", "S"),
        ("r", "G", "m", "G", "r", "S"),
    ),
    "bhupali": (
        ("R", "S"),
        ("G", "R", "S"),
        ("P", "G", "R", "S"),
        ("D", "P", "G", "R", "S"),
        ("G", "P", "D", "S'"),
        ("S'", "D", "P", "G", "R", "S"),
        (".D", "S", "R", "G", "R", "S"),
    ),
}


@dataclass(frozen=True)
class TihaiNote:
    repetition: int        # 1, 2, or 3
    note_index: int        # 0-based within palla
    symbol: str
    freq_hz: float
    key_id: int
    beat_offset: float     # Exact matra offset from tihai start (0.0 .. target_span_matras)
    duration_matras: float
    velocity: float
    is_final_sam: bool


@dataclass(frozen=True)
class TihaiPlan:
    raga_key: str
    taal_key: str
    start_matra: int                # 1..num_matras
    target_sam_matra: int           # Always taal.sam_matra (1)
    span_matras: float              # Exact beats from Rep 1 onset to final note onset (Sam)
    cycles_spanned: int             # 1 = same upcoming Sam, 2 = next cycle's Sam, etc.
    subdivision: int                # Notes per matra (1=barabar, 2=dugun, 3=tigun, 4=chaugun)
    note_duration_matras: float     # 1 / subdivision
    palla_symbols: tuple[str, ...]
    palla_duration_matras: float    # P_full = len(palla) / subdivision
    dam_matras: float               # Exact equal rest between repetitions (0 = bedam)
    is_bedam: bool
    notes: tuple[TihaiNote, ...]
    bpm: float
    total_duration_s: float         # Seconds from Rep 1 onset to final note onset (Sam)
    validation: ValidationResult

    def format_notation(self) -> str:
        palla_str = " ".join(self.palla_symbols)
        if self.is_bedam:
            return f"({palla_str}) x3 [bedam, {self.subdivision}x/beat]"
        return f"{palla_str} [dam {self.dam_matras:g}]  {palla_str} [dam {self.dam_matras:g}]  {palla_str}"


def _build_tihai_notes(
    palla: tuple[str, ...],
    subdivision: int,
    dam_matras: float,
    sa_hz: float,
    tuning: str,
) -> tuple[TihaiNote, ...]:
    d = 1.0 / float(subdivision)
    p_full = len(palla) * d
    sa_midi = int(round(69.0 + 12.0 * math.log2(max(sa_hz, 40.0) / 440.0)))
    notes: list[TihaiNote] = []

    for rep in range(3):
        rep_start_beat = rep * (p_full + dam_matras)
        # Progressive musical intensity across the 3 repetitions -> triumphant Sam landing
        rep_vel_base = 0.72 + 0.09 * rep
        for idx, sym in enumerate(palla):
            is_last_note = (rep == 2) and (idx == len(palla) - 1)
            beat_off = rep_start_beat + idx * d
            vel = 0.96 if is_last_note else min(0.92, rep_vel_base + (0.04 if idx == 0 else 0.0))
            notes.append(
                TihaiNote(
                    repetition=rep + 1,
                    note_index=idx,
                    symbol=sym,
                    freq_hz=symbol_to_hz(sym, sa_hz, tuning=tuning),
                    key_id=symbol_to_key_id(sym, sa_midi),
                    beat_offset=beat_off,
                    duration_matras=d * (1.5 if is_last_note else 0.90),
                    velocity=round(vel, 3),
                    is_final_sam=is_last_note,
                )
            )
    return tuple(notes)


def available_matras_to_sam(start_matra: int, num_matras: int) -> float:
    """Exact matra span from `start_matra` (1..N) to the next Sam (N+1 ≡ 1).

    Example (Teentaal, N=16):
      start_matra=9  -> 8.0 matras (beats 9..16, lands on 17 ≡ Sam)
      start_matra=7  -> 10.0 matras
      start_matra=1  -> 16.0 matras (full cycle back to Sam)
    """
    m = ((int(start_matra) - 1) % num_matras) + 1
    span = float(num_matras - (m - 1))
    return span


class TihaiGenerator:
    """Generates mathematically exact, raga-validated tihai plans landing on Sam."""

    def __init__(
        self,
        raga: str | RagaDefinition = "yaman",
        taal: str | TaalDefinition = "teentaal",
        tuning: str = "just",
    ) -> None:
        self.raga: RagaDefinition = get_raga(raga) if isinstance(raga, str) else raga
        self.taal: TaalDefinition = get_taal(taal) if isinstance(taal, str) else taal
        self.tuning = tuning
        self.validator = RagaValidator(self.raga)

    def _candidate_pallas(self) -> list[tuple[str, ...]]:
        preset = list(_TIHAI_PALLAS.get(self.raga.key, ()))
        if preset:
            return preset
        # Dynamically derive authentic raga-specific pallas ending on S / S' for all 35+ ragas!
        derived: list[tuple[str, ...]] = []
        for src in (self.raga.pakad, *self.raga.characteristic_phrases, self.raga.avaroha, self.raga.aroha):
            if src and strip_saptak(src[-1]) == "S":
                for k in (3, 4, 5, 6, 2):
                    if len(src) >= k:
                        sub = src[-k:]
                        if sub not in derived:
                            derived.append(sub)
        # Always include tail of avaroha ending on S as guaranteed fallback
        if self.raga.avaroha and strip_saptak(self.raga.avaroha[-1]) == "S":
            for k in (3, 4, 5, 2):
                if len(self.raga.avaroha) >= k:
                    sub = self.raga.avaroha[-k:]
                    if sub not in derived:
                        derived.append(sub)
        if not derived:
            derived.append(("S",))
        return derived

    def generate(
        self,
        start_matra: int,
        bpm: float,
        sa_hz: float = 196.04,
        preferred_subdivisions: tuple[int, ...] = (2, 1, 3, 4),
        max_cycles: int = 2,
    ) -> TihaiPlan:
        """Solve an exact Sam-synchronized tihai plan for `start_matra` and `bpm`."""
        if bpm <= 0.0:
            raise ValueError(f"bpm must be positive, got {bpm}")

        base_span = available_matras_to_sam(start_matra, self.taal.num_matras)
        pallas = self._candidate_pallas()

        # Score exact valid candidates (prefer clean integer/half-beat dam, bedam, ideal duration)
        best_tuple: Optional[tuple[float, int, int, tuple[str, ...], float, ValidationResult, float]] = None

        for cycles in range(1, max_cycles + 1):
            span = base_span if cycles == 1 else (base_span + (cycles - 1) * self.taal.num_matras)
            # Avoid absurdly short (< 3 beats) or huge (> 24 beats) spans when another option exists
            for subdiv in preferred_subdivisions:
                d = 1.0 / float(subdiv)
                for palla in pallas:
                    val = self.validator.validate_phrase(palla, require_nyasa_end=True)
                    if not val.valid:
                        continue
                    # Landing note must be Sa for decisive Sam resolution
                    if strip_saptak(palla[-1]) != "S":
                        continue

                    p_full = len(palla) * d
                    # Exact Sam formula: D = (S - 3 * P_full + d) / 2
                    dam = (span - 3.0 * p_full + d) / 2.0
                    if dam < -1e-9:
                        continue
                    if abs(dam) <= 1e-9:
                        dam = 0.0

                    # Keep rests musically tight (don't exceed 2.5x the palla length)
                    if dam > max(2.5, p_full * 1.6):
                        continue

                    # Verify dam aligns cleanly to the rhythmic grid (quarter-beat or subdivision grid)
                    grid_step = 1.0 / float(subdiv)
                    scaled_dam = dam / grid_step
                    if abs(scaled_dam - round(scaled_dam)) > 1e-6:
                        # Also allow half-beat dam
                        if abs(dam * 2.0 - round(dam * 2.0)) > 1e-6:
                            continue

                    # Rank candidate musicality (pure deterministic scoring!)
                    score = 0.0
                    score += 4.0 if cycles == 1 else 0.0
                    score += 2.5 if dam == 0.0 else (2.0 if abs(dam - round(dam)) < 1e-6 else 1.2)
                    score += 1.5 if abs(dam - 0.5) < 1e-6 or abs(dam - 1.0) < 1e-6 else 0.0
                    # Prefer rich 3-to-5 note pallas over tiny 2-note fragments
                    score += 1.6 if 3 <= len(palla) <= 5 else (0.8 if len(palla) >= 6 else 0.2)
                    # Favor reasonable comfortable note speed (around 160-360 notes/min)
                    notes_per_min = bpm * subdiv
                    if 120.0 <= notes_per_min <= 340.0:
                        score += 1.8
                    elif notes_per_min > 480.0:
                        score -= 2.5
                    # Slightly favor preferred_subdivisions order
                    score += 0.4 if subdiv in (1, 2) else 0.1
                    score += val.adherence_score

                    cand = (score, cycles, subdiv, palla, dam, val, span)
                    if best_tuple is None or cand[0] > best_tuple[0]:
                        best_tuple = cand

            # If cycle 1 already gave a strong clean solution, don't stretch to cycle 2
            if best_tuple is not None and best_tuple[0] >= 7.0:
                break

        # Mathematical guarantee fallback: simple 1-note or 2-note palla solved exactly
        if best_tuple is None:
            span = base_span
            if span < 3.0:
                span += self.taal.num_matras
            cycles = 1 if span == base_span else 2
            subdiv = 1
            palla = pallas[0][-2:] if len(pallas[0]) >= 2 else pallas[0]
            d = 1.0
            p_full = len(palla) * d
            while (span - 3.0 * p_full + d) < 0.0:
                span += self.taal.num_matras
                cycles += 1
            dam = (span - 3.0 * p_full + d) / 2.0
            val = self.validator.validate_phrase(palla, require_nyasa_end=True)
            best_tuple = (0.0, cycles, subdiv, palla, dam, val, span)

        _, cycles, subdiv, palla, dam, val, span = best_tuple
        notes = _build_tihai_notes(palla, subdiv, dam, sa_hz=sa_hz, tuning=self.tuning)
        # Double-check final note beat offset matches exact `span` to floating-point precision
        assert abs(notes[-1].beat_offset - span) < 1e-8, (
            f"Internal Sam sync mismatch: final={notes[-1].beat_offset}, span={span}"
        )
        total_s = span * (60.0 / bpm)
        return TihaiPlan(
            raga_key=self.raga.key,
            taal_key=self.taal.key,
            start_matra=((int(start_matra) - 1) % self.taal.num_matras) + 1,
            target_sam_matra=self.taal.sam_matra,
            span_matras=span,
            cycles_spanned=cycles,
            subdivision=subdiv,
            note_duration_matras=1.0 / float(subdiv),
            palla_symbols=palla,
            palla_duration_matras=len(palla) / float(subdiv),
            dam_matras=dam,
            is_bedam=(dam == 0.0),
            notes=notes,
            bpm=float(bpm),
            total_duration_s=total_s,
            validation=val,
        )
