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
    ornament_notes: str = ""               # Guidance on characteristic meend/andolan/kan behaviour
    directional_notes: str = ""            # Notes on directional/vakra/varjit restrictions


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


from pathlib import Path
import json
from typing import Optional

from .catalog import RAGA_ALIASES, THAATS, build_comprehensive_ragas

RAGAS: dict[str, RagaDefinition] = build_comprehensive_ragas(RagaDefinition)
DEFAULT_CUSTOM_RAGAS_PATH = Path(__file__).resolve().parent.parent / "models" / "custom_ragas.json"


def _normalize_raga_key(name: str) -> str:
    k = name.strip().lower().replace("-", "_").replace(" ", "_")
    return RAGA_ALIASES.get(k, k)


def get_raga(name: str) -> RagaDefinition:
    key = _normalize_raga_key(name)
    if key not in RAGAS:
        raise ValueError(f"Unknown raga {name!r}. Available ({len(RAGAS)}): {sorted(RAGAS)[:12]}...")
    return RAGAS[key]


def search_ragas(query: str = "", thaat: Optional[str] = None) -> list[RagaDefinition]:
    q = query.strip().lower()
    items = list(RAGAS.values())
    if thaat and thaat.lower() != "all":
        items = [r for r in items if r.thaat.lower() == thaat.strip().lower()]
    if q:
        items = [
            r for r in items
            if q in r.name.lower() or q in r.key or q in r.thaat.lower()
        ]
    return sorted(items, key=lambda r: (r.thaat, r.name))


def add_or_update_raga(raga: RagaDefinition) -> RagaDefinition:
    if not raga.allowed_swaras or "S" not in raga.allowed_swaras:
        raise ValueError("Custom raga must include 'S' in allowed_swaras")
    RAGAS[raga.key] = raga
    return raga


def save_custom_raga(raga: RagaDefinition, path: Optional[str | Path] = None) -> Path:
    add_or_update_raga(raga)
    out = Path(path) if path is not None else DEFAULT_CUSTOM_RAGAS_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if out.exists():
        try:
            existing = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing[raga.key] = {
        "key": raga.key,
        "name": raga.name,
        "thaat": raga.thaat,
        "jati": raga.jati,
        "time_of_day": raga.time_of_day,
        "vadi": raga.vadi,
        "samvadi": raga.samvadi,
        "allowed_swaras": sorted(raga.allowed_swaras),
        "varjit_swaras": sorted(raga.varjit_swaras),
        "nyasa_swaras": sorted(raga.nyasa_swaras),
        "aroha": list(raga.aroha),
        "avaroha": list(raga.avaroha),
        "pakad": list(raga.pakad),
        "characteristic_phrases": [list(p) for p in raga.characteristic_phrases],
        "forbidden_bigrams": [list(b) for b in raga.forbidden_bigrams],
        "kan_hints": dict(raga.kan_hints),
        "max_step_semitones": raga.max_step_semitones,
        "ornament_notes": raga.ornament_notes,
        "directional_notes": raga.directional_notes,
    }
    out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return out


def load_custom_ragas(path: Optional[str | Path] = None) -> int:
    p = Path(path) if path is not None else DEFAULT_CUSTOM_RAGAS_PATH
    if not p.exists():
        return 0
    data = json.loads(p.read_text(encoding="utf-8"))
    count = 0
    for key, raw in data.items():
        raga = RagaDefinition(
            key=_normalize_raga_key(raw.get("key", key)),
            name=str(raw["name"]),
            thaat=str(raw.get("thaat", "Custom")),
            jati=str(raw.get("jati", "Sampurna")),
            time_of_day=str(raw.get("time_of_day", "Any time")),
            vadi=str(raw.get("vadi", "G")),
            samvadi=str(raw.get("samvadi", "N")),
            allowed_swaras=frozenset(raw["allowed_swaras"]),
            varjit_swaras=frozenset(raw.get("varjit_swaras", [])),
            nyasa_swaras=frozenset(raw.get("nyasa_swaras", ["S"])),
            aroha=tuple(raw["aroha"]),
            avaroha=tuple(raw["avaroha"]),
            pakad=tuple(raw["pakad"]),
            characteristic_phrases=tuple(tuple(p) for p in raw.get("characteristic_phrases", [])),
            forbidden_bigrams=frozenset((b[0], b[1]) for b in raw.get("forbidden_bigrams", [])),
            kan_hints=dict(raw.get("kan_hints", {})),
            max_step_semitones=int(raw.get("max_step_semitones", 6)),
            ornament_notes=str(raw.get("ornament_notes", "")),
            directional_notes=str(raw.get("directional_notes", "")),
        )
        add_or_update_raga(raga)
        count += 1
    return count


# Load any saved user-defined custom ragas automatically on import
load_custom_ragas()
