"""Hindustani classical raga grammar and phrase representations.

Phase 6 starts with **Raag Yaman** as the primary validated raga, plus two contrasting
companion ragas (`bhairav`, `bhupali`) to verify generality across thaats and jatis.

Symbols follow the project's canonical convention (`music/swara.py`):
- Lowercase = komal (`r`, `g`, `d`, `n`), `m` = shuddha Ma
- Uppercase = shuddha (`S`, `R`, `G`, `P`, `D`, `N`), `M` = tivra Ma
- Saptak markers: `.` = Mandra (-1), none = Madhya (0), `'` = Taar (+1)
"""

from __future__ import annotations

from dataclasses import dataclass

from music.swara import SWARA_DEFINITIONS

_SWARA_INDEX: dict[str, int] = {defn[0]: idx for idx, defn in enumerate(SWARA_DEFINITIONS)}
_JI_CENTS: dict[str, float] = {defn[0]: defn[3] for defn in SWARA_DEFINITIONS}
_ET_CENTS: dict[str, float] = {defn[0]: defn[2] for defn in SWARA_DEFINITIONS}


def strip_saptak(symbol: str) -> str:
    return symbol.replace(".", "").replace("'", "").strip()


def split_saptak(symbol: str) -> tuple[str, int]:
    """Return `(base_swara, saptak)` from e.g. `'.N' -> ('N', -1)` or \"R'\" -> ('R', 1)."""
    s = symbol.strip()
    saptak = 0
    while s.startswith("."):
        saptak -= 1
        s = s[1:]
    while s.endswith("'"):
        saptak += 1
        s = s[:-1]
    if s not in _SWARA_INDEX:
        raise ValueError(f"Unknown Hindustani swara symbol {symbol!r}")
    return s, saptak


def symbol_to_cents(symbol: str, tuning: str = "just") -> float:
    base, saptak = split_saptak(symbol)
    table = _JI_CENTS if tuning == "just" else _ET_CENTS
    return saptak * 1200.0 + table[base]


def symbol_to_hz(symbol: str, sa_hz: float, tuning: str = "just") -> float:
    return sa_hz * (2.0 ** (symbol_to_cents(symbol, tuning=tuning) / 1200.0))


def symbol_to_key_id(symbol: str, sa_midi: int = 60) -> int:
    base, saptak = split_saptak(symbol)
    return sa_midi + saptak * 12 + _SWARA_INDEX[base]


@dataclass(frozen=True)
class RagaDefinition:
    key: str
    name: str
    thaat: str
    jati: str
    time_of_day: str
    vadi: str
    samvadi: str
    allowed_swaras: frozenset[str]
    varjit_swaras: frozenset[str]
    nyasa_swaras: frozenset[str]
    aroha: tuple[str, ...]
    avaroha: tuple[str, ...]
    pakad: tuple[str, ...]
    characteristic_phrases: tuple[tuple[str, ...], ...]
    forbidden_bigrams: frozenset[tuple[str, str]]
    kan_hints: dict[str, str]              # target base swara -> typical grace-note base swara
    max_step_semitones: int = 5            # Prevent wild unidiomatic leaps during alap responses


def build_transition_weights(raga: RagaDefinition) -> dict[str, dict[str, float]]:
    """Derive a controlled Markov transition map from aroha, avaroha, pakad & prayogas."""
    weights: dict[str, dict[str, float]] = {}

    def _add_seq(seq: tuple[str, ...], w: float) -> None:
        for a, b in zip(seq, seq[1:]):
            if (strip_saptak(a), strip_saptak(b)) in raga.forbidden_bigrams:
                continue
            weights.setdefault(a, {})
            weights[a][b] = weights[a].get(b, 0.0) + w

    _add_seq(raga.aroha, 1.0)
    _add_seq(raga.avaroha, 1.0)
    _add_seq(raga.pakad, 2.2)
    for phrase in raga.characteristic_phrases:
        _add_seq(phrase, 1.8)

    # Also allow gentle base-swara rest/return links on vadi, samvadi, and Sa
    for sym in list(weights.keys()):
        base = strip_saptak(sym)
        if base in raga.nyasa_swaras:
            weights[sym][sym] = weights[sym].get(sym, 0.0) + 0.25
    return weights


RAGAS: dict[str, RagaDefinition] = {
    "yaman": RagaDefinition(
        key="yaman",
        name="Raag Yaman",
        thaat="Kalyan",
        jati="Sampurna-Sampurna",
        time_of_day="First quarter of night (evening)",
        vadi="G",
        samvadi="N",
        allowed_swaras=frozenset({"S", "R", "G", "M", "P", "D", "N"}),
        varjit_swaras=frozenset({"r", "g", "m", "d", "n"}),
        nyasa_swaras=frozenset({"S", "R", "G", "P", "N"}),
        aroha=(".N", "R", "G", "M", "D", "N", "S'"),
        avaroha=("S'", "N", "D", "P", "M", "G", "R", "S"),
        pakad=(".N", "R", "G", "R", ".N", "R", "S"),
        characteristic_phrases=(
            (".N", "R", "G", "R", "S"),
            (".N", "R", "G", "M", "P"),
            (".N", "R", "M", "G", "R", "S"),
            ("G", "M", "P", "M", "G", "R", "S"),
            ("G", "M", "D", "N", "S'"),
            ("G", "M", "D", "P"),
            ("P", "M", "G", "R", "S"),
            ("N", "R'", "G'", "R'", "S'"),
            ("D", "N", "R'", "S'"),
            ("R", "G", "R", ".N", ".D", ".N", "S"),
        ),
        forbidden_bigrams=frozenset({
            ("S", "P"),  # Avoid abrupt unornamented Sa->Pa leaps in Yaman responses
            ("S", "D"),
            ("R", "P"),
            ("R", "D"),
            ("P", "R"),
            ("P", "S"),
            ("N", "G"),
        }),
        kan_hints={"R": "G", "P": "M", "G": "M", "S": "N", "D": "N"},
        max_step_semitones=5,
    ),
    "bhairav": RagaDefinition(
        key="bhairav",
        name="Raag Bhairav",
        thaat="Bhairav",
        jati="Sampurna-Sampurna",
        time_of_day="Early morning (dawn)",
        vadi="d",
        samvadi="r",
        allowed_swaras=frozenset({"S", "r", "G", "m", "P", "d", "N"}),
        varjit_swaras=frozenset({"R", "g", "M", "D", "n"}),
        nyasa_swaras=frozenset({"S", "r", "m", "P", "d"}),
        aroha=("S", "r", "G", "m", "P", "d", "N", "S'"),
        avaroha=("S'", "N", "d", "P", "m", "G", "r", "S"),
        pakad=("G", "m", "d", "P", "G", "m", "r", "S"),
        characteristic_phrases=(
            ("S", "r", "G", "m", "P"),
            ("G", "m", "d", "P"),
            ("G", "m", "r", "S"),
            ("m", "P", "d", "N", "S'"),
            ("S'", "N", "d", "P", "m"),
            ("P", "d", "m", "G", "r", "S"),
            (".N", "S", "r", "S"),
            (".d", ".N", "S", "r", "S"),
        ),
        forbidden_bigrams=frozenset({
            ("S", "P"),
            ("r", "d"),
            ("G", "d"),  # Classic Bhairav passes through m (G-m-d)
            ("d", "r"),
        }),
        kan_hints={"r": "S", "d": "P", "m": "G", "P": "m"},
        max_step_semitones=5,
    ),
    "bhupali": RagaDefinition(
        key="bhupali",
        name="Raag Bhupali",
        thaat="Kalyan",
        jati="Audav-Audav",
        time_of_day="Early evening",
        vadi="G",
        samvadi="D",
        allowed_swaras=frozenset({"S", "R", "G", "P", "D"}),
        varjit_swaras=frozenset({"r", "g", "m", "M", "d", "n", "N"}),
        nyasa_swaras=frozenset({"S", "R", "G", "P", "D"}),
        aroha=("S", "R", "G", "P", "D", "S'"),
        avaroha=("S'", "D", "P", "G", "R", "S"),
        pakad=("G", "R", "S", ".D", "S", "R", "G"),
        characteristic_phrases=(
            ("S", "R", "G", "R", "S"),
            ("G", "R", "P", "G"),
            ("G", "P", "D", "P", "G", "R", "S"),
            ("P", "G", "D", "P", "G", "R", "S"),
            ("S", "R", "G", "P", "D", "S'"),
            ("S'", "D", "P", "G", "R", "S"),
            (".D", "S", "R", "G", "R", "S"),
        ),
        forbidden_bigrams=frozenset({
            ("S", "P"),
            ("D", "R"),
        }),
        kan_hints={"G": "P", "P": "D", "R": "G", "D": "S"},
        max_step_semitones=5,
    ),
}


def get_raga(name: str) -> RagaDefinition:
    key = name.strip().lower()
    if key not in RAGAS:
        raise ValueError(f"Unknown raga {name!r}. Supported ragas: {sorted(RAGAS)}")
    return RAGAS[key]
