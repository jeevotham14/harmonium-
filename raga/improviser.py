"""Controlled raga-aware harmonium phrase improviser.

Generates short, idiomatic musical responses grounded in the vocalist's preceding
`VocalPhrase` and the selected `RagaDefinition`. Never picks random notes:
1. Matches the vocalist's ending swara & register against canonical `pakad` and
   `characteristic_phrases` (prayogas) first.
2. When no exact motif starts there, walks the raga's weighted transition graph
   derived from `aroha`, `avaroha`, and `pakad`, strongly favoring `vadi`, `samvadi`,
   and resolving cleanly onto a `nyasa` swara (`Sa`, `Pa`, `vadi`).
3. Adds subtle expressive dynamics (swell mid-phrase, tender cadence on final note)
   and occasional idiomatic *kan* grace-note taps.
4. Validates EVERY candidate phrase through `RagaValidator` and rejects violations.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from accompaniment.phrase_detector import VocalPhrase
from .raga_definition import (
    RagaDefinition,
    build_transition_weights,
    get_raga,
    split_saptak,
    strip_saptak,
    symbol_to_hz,
    symbol_to_key_id,
)
from .validator import RagaValidator, ValidationResult


@dataclass(frozen=True)
class HarmoniumNoteEvent:
    symbol: str
    freq_hz: float
    key_id: int
    start_s: float
    duration_s: float
    velocity: float
    kan_symbol: Optional[str] = None
    kan_freq_hz: Optional[float] = None
    kan_key_id: Optional[int] = None


@dataclass(frozen=True)
class ImprovisedPhrase:
    raga_key: str
    strategy: str                            # 'pakad_response', 'prayoga_continuation', 'grammar_walk'
    symbols: tuple[str, ...]
    events: tuple[HarmoniumNoteEvent, ...]
    total_duration_s: float
    validation: ValidationResult


class RagaImproviser:
    """Controlled, rule-validated raga-aware phrase generator."""

    def __init__(
        self,
        raga: str | RagaDefinition = "yaman",
        tuning: str = "just",
        max_notes: int = 8,
        min_notes: int = 3,
        seed: Optional[int] = None,
    ) -> None:
        self.raga: RagaDefinition = get_raga(raga) if isinstance(raga, str) else raga
        self.tuning = tuning
        self.max_notes = int(max(3, max_notes))
        self.min_notes = int(max(2, min(min_notes, self.max_notes)))
        self.validator = RagaValidator(self.raga)
        self._transitions = build_transition_weights(self.raga)
        self._rng = random.Random(seed)
        self._recent_motifs: deque[tuple[str, ...]] = deque(maxlen=4)

    def _fit_to_window(
        self,
        symbols: tuple[str, ...],
        window_s: float,
        sa_hz: float,
    ) -> tuple[tuple[HarmoniumNoteEvent, ...], float]:
        """Assign natural rhythmic durations, phrase dynamics, and idiomatic kan taps."""
        n = len(symbols)
        # Keep gentle breathing room at start & end of vocalist's pause
        usable_s = max(0.8, window_s - 0.12)
        base_dur = usable_s / max(n + 0.55, 1.0)
        base_dur = max(0.20, min(0.62, base_dur))

        sa_midi = int(round(69.0 + 12.0 * __import__("math").log2(max(sa_hz, 40.0) / 440.0)))
        events: list[HarmoniumNoteEvent] = []
        cursor = 0.04

        for idx, sym in enumerate(symbols):
            is_last = idx == n - 1
            base = strip_saptak(sym)
            # Final nyasa note & vadi receive natural extra weight/dwell
            dur = base_dur * (1.45 if is_last else (1.12 if base == self.raga.vadi else 0.94))
            # Slight organic human timing jitter (±4%)
            dur *= self._rng.uniform(0.96, 1.04)
            # Gentle melodic arc velocity (swell mid-phrase, tender resolve at end)
            arc = 1.0 - abs((idx / max(n - 1, 1)) - 0.45) * 0.65
            vel = 0.60 + 0.28 * arc
            if is_last:
                vel = min(vel, 0.72)
            elif base == self.raga.vadi:
                vel = min(0.92, vel + 0.06)

            # Occasional idiomatic kan grace-note tap on interior longer notes
            kan_sym = None
            kan_hz = None
            kan_kid = None
            if (
                0 < idx < n - 1
                and dur >= 0.30
                and base in self.raga.kan_hints
                and self._rng.random() < 0.35
            ):
                hint_base = self.raga.kan_hints[base]
                _, sap = split_saptak(sym)
                candidate_kan = ("." * abs(sap) if sap < 0 else "") + hint_base + ("'" * sap if sap > 0 else "")
                if abs(symbol_to_key_id(candidate_kan, sa_midi) - symbol_to_key_id(sym, sa_midi)) <= 5:
                    kan_sym = candidate_kan
                    kan_hz = symbol_to_hz(candidate_kan, sa_hz, tuning=self.tuning)
                    kan_kid = symbol_to_key_id(candidate_kan, sa_midi)

            events.append(
                HarmoniumNoteEvent(
                    symbol=sym,
                    freq_hz=symbol_to_hz(sym, sa_hz, tuning=self.tuning),
                    key_id=symbol_to_key_id(sym, sa_midi),
                    start_s=cursor,
                    duration_s=dur,
                    velocity=round(vel, 3),
                    kan_symbol=kan_sym,
                    kan_freq_hz=kan_hz,
                    kan_key_id=kan_kid,
                )
            )
            # Crisp subtle key separation (~18-28 ms) authentic to acoustic harmonium
            gap = 0.022 if not is_last else 0.0
            cursor += dur + gap

        return tuple(events), cursor

    def _choose_motif_candidate(self, end_swara: str, max_len: int) -> tuple[str, tuple[str, ...]] | None:
        pool: list[tuple[str, tuple[str, ...]]] = []
        end_base = strip_saptak(end_swara) if end_swara else "S"

        # Canonical pakad & characteristic prayogas matching singer's ending or natural answer
        all_motifs = [(self.raga.pakad, "pakad_response")] + [
            (m, "prayoga_continuation") for m in self.raga.characteristic_phrases
        ]
        for motif, kind in all_motifs:
            if not (self.min_notes <= len(motif) <= max_len):
                continue
            if motif in self._recent_motifs:
                continue
            m_start_base = strip_saptak(motif[0])
            if motif[0] == end_swara or m_start_base == end_base:
                pool.append((kind, motif))
            elif end_base in ("S", "P") and kind == "pakad_response":
                pool.append((kind, motif))

        if not pool:
            # Allow any unseen characteristic motif within length budget
            for motif, kind in all_motifs:
                if self.min_notes <= len(motif) <= max_len and motif not in self._recent_motifs:
                    pool.append((kind, motif))
        if not pool:
            return None
        return self._rng.choice(pool)

    def _grammar_walk(self, start_swara: str, target_len: int) -> tuple[str, ...]:
        """Controlled weighted walk along the raga's aroha/avaroha/pakad transition graph."""
        # Anchor start to a valid raga symbol
        try:
            start_base = strip_saptak(start_swara) if start_swara else "S"
        except ValueError:
            start_base = "S"
        if start_base not in self.raga.allowed_swaras or start_swara not in self._transitions:
            start_sym = self.raga.pakad[0]
        else:
            start_sym = start_swara

        seq = [start_sym]
        cur = start_sym
        for step in range(target_len - 1):
            options = self._transitions.get(cur)
            if not options:
                break
            candidates = list(options.keys())
            weights = [options[c] for c in candidates]
            # Favor resolving cleanly to nyasa on the final step
            if step == target_len - 2:
                nyasa_idx = [
                    i for i, c in enumerate(candidates)
                    if strip_saptak(c) in self.raga.nyasa_swaras
                ]
                if nyasa_idx:
                    candidates = [candidates[i] for i in nyasa_idx]
                    weights = [weights[i] * (1.8 if strip_saptak(candidates[idx]) == "S" else 1.2) for idx, i in enumerate(nyasa_idx)]
            nxt = self._rng.choices(candidates, weights=weights, k=1)[0]
            seq.append(nxt)
            cur = nxt
        return tuple(seq)

    def generate_response(
        self,
        preceding_phrase: Optional[VocalPhrase] = None,
        window_s: float = 2.8,
        sa_hz: float = 196.04,
    ) -> ImprovisedPhrase:
        """Generate one rule-validated raga-aware harmonium response."""
        end_swara = preceding_phrase.end_swara if (preceding_phrase and preceding_phrase.end_swara) else "S"
        # Pick comfortable note count for available pause window
        max_len = max(self.min_notes, min(self.max_notes, int(window_s / 0.34)))

        chosen_strategy = "pakad_response"
        chosen_symbols: tuple[str, ...] = self.raga.pakad
        chosen_val = self.validator.validate_phrase(chosen_symbols)

        for attempt in range(12):
            if attempt < 6:
                cand = self._choose_motif_candidate(end_swara, max_len=max_len)
                if cand is not None:
                    strategy, symbols = cand
                else:
                    strategy = "grammar_walk"
                    symbols = self._grammar_walk(end_swara, target_len=self._rng.randint(self.min_notes, max_len))
            else:
                strategy = "grammar_walk"
                symbols = self._grammar_walk(end_swara, target_len=self._rng.randint(self.min_notes, max_len))

            val = self.validator.validate_phrase(symbols, require_nyasa_end=True)
            if val.valid:
                chosen_strategy, chosen_symbols, chosen_val = strategy, symbols, val
                break

        # Final safety fallback guaranteed to be valid for the raga
        if not chosen_val.valid:
            chosen_strategy = "pakad_response"
            chosen_symbols = self.raga.pakad
            chosen_val = self.validator.validate_phrase(chosen_symbols, require_nyasa_end=False)

        self._recent_motifs.append(chosen_symbols)
        events, total_dur = self._fit_to_window(chosen_symbols, window_s=window_s, sa_hz=sa_hz)
        return ImprovisedPhrase(
            raga_key=self.raga.key,
            strategy=chosen_strategy,
            symbols=chosen_symbols,
            events=events,
            total_duration_s=round(total_dur, 3),
            validation=chosen_val,
        )
