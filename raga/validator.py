"""Rule validator verifying every generated phrase adheres to raga grammar."""

from __future__ import annotations

from dataclasses import dataclass

from .raga_definition import RagaDefinition, strip_saptak, symbol_to_key_id


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    adherence_score: float       # [0..1] transparent rule score
    violations: tuple[str, ...]


class RagaValidator:
    """Checks melodic phrases against allowed swaras, forbidden bigrams, leaps & nyasa."""

    def __init__(self, raga: RagaDefinition) -> None:
        self.raga = raga

    def validate_phrase(
        self,
        symbols: tuple[str, ...] | list[str],
        require_nyasa_end: bool = True,
    ) -> ValidationResult:
        if not symbols:
            return ValidationResult(valid=False, adherence_score=0.0, violations=("empty_phrase",))

        violations: list[str] = []
        r = self.raga

        # 1. Every swara must belong to the raga (no varjit swaras!)
        for sym in symbols:
            try:
                base = strip_saptak(sym)
            except Exception:
                violations.append(f"invalid_symbol:{sym}")
                continue
            if base in r.varjit_swaras or base not in r.allowed_swaras:
                violations.append(f"varjit_swara:{sym}")

        # 2. Forbidden bigrams & excessive leaps
        for a, b in zip(symbols, symbols[1:]):
            try:
                ba, bb = strip_saptak(a), strip_saptak(b)
                if (ba, bb) in r.forbidden_bigrams:
                    violations.append(f"forbidden_bigram:{a}->{b}")
                leap = abs(symbol_to_key_id(b) - symbol_to_key_id(a))
                if leap > r.max_step_semitones:
                    violations.append(f"excessive_leap:{a}->{b}({leap}st)")
            except Exception:
                violations.append(f"invalid_transition:{a}->{b}")

        # 3. Cadential resolution check
        end_base = strip_saptak(symbols[-1])
        ended_nyasa = end_base in r.nyasa_swaras
        if require_nyasa_end and not ended_nyasa:
            violations.append(f"non_nyasa_ending:{symbols[-1]}")

        # Compute transparent adherence score
        score = 1.0
        for v in violations:
            if v.startswith(("varjit_swara", "invalid_")):
                score -= 0.45
            elif v.startswith("forbidden_bigram"):
                score -= 0.30
            elif v.startswith("excessive_leap"):
                score -= 0.20
            else:
                score -= 0.15

        # Slight bonus for touching vadi or samvadi (core raga identity!)
        bases = {strip_saptak(s) for s in symbols}
        if not violations:
            if r.vadi not in bases and r.samvadi not in bases:
                score = min(score, 0.92)
        score = max(0.0, min(1.0, score))

        return ValidationResult(
            valid=(len(violations) == 0),
            adherence_score=round(score, 3),
            violations=tuple(violations),
        )
