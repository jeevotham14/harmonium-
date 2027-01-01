"""Comprehensive Hindustani Classical Taal Library (15+ taals + custom JSON support)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

ALL_LAYAKARI: tuple[str, ...] = ("Thah (1x)", "Dugun (2x)", "Tigun (3x)", "Chaugun (4x)")


@dataclass(frozen=True)
class TaalDefinition:
    key: str
    name: str
    num_matras: int
    vibhags: tuple[int, ...]             # Beat lengths of each vibhag (sum == num_matras)
    sam_matra: int                       # 1-indexed (always 1)
    tali_matras: frozenset[int]          # 1-indexed clap matras
    khali_matras: frozenset[int]         # 1-indexed wave/open matras
    theka_bols: tuple[str, ...]          # Canonical theka syllables (length == num_matras)
    bayan_pattern: tuple[float, ...]     # Expected bass-drum (bayan) presence [0..1] per matra
    default_bpm: float = 110.0
    layakari: tuple[str, ...] = ALL_LAYAKARI
    notes: str = ""

    def marker_for_matra(self, matra: int) -> str:
        if matra == self.sam_matra:
            return "SAM"
        if matra in self.khali_matras:
            return "KHALI"
        if matra in self.tali_matras:
            return "TALI"
        return ""

    def vibhag_for_matra(self, matra: int) -> int:
        acc = 0
        for idx, length in enumerate(self.vibhags, start=1):
            acc += length
            if matra <= acc:
                return idx
        return len(self.vibhags)

    def bol_for_matra(self, matra: int) -> str:
        if 1 <= matra <= self.num_matras:
            return self.theka_bols[matra - 1]
        return ""

    def format_structure(self) -> str:
        parts: list[str] = []
        acc = 0
        vib_idx = 0
        for m in range(1, self.num_matras + 1):
            lbl = "X" if m == self.sam_matra else ("0" if m in self.khali_matras else ("T" if m in self.tali_matras else "."))
            parts.append(f"{lbl}:{self.theka_bols[m - 1]}")
            acc += 1
            if vib_idx < len(self.vibhags) and acc == self.vibhags[vib_idx]:
                if m < self.num_matras:
                    parts.append("|")
                acc = 0
                vib_idx += 1
        return " ".join(parts)


TAALS: dict[str, TaalDefinition] = {
    "teentaal": TaalDefinition(
        key="teentaal", name="Teentaal", num_matras=16, vibhags=(4, 4, 4, 4),
        sam_matra=1, tali_matras=frozenset({1, 5, 13}), khali_matras=frozenset({9}),
        theka_bols=("Dha", "Dhin", "Dhin", "Dha", "Dha", "Dhin", "Dhin", "Dha",
                    "Dha", "Tin", "Tin", "Ta", "Ta", "Dhin", "Dhin", "Dha"),
        bayan_pattern=(1, 1, 1, 1, 1, 1, 1, 1, 0.9, 0, 0, 0, 0, 1, 1, 1),
        default_bpm=120.0, notes="Most widely used 16-matra taal in khayal and instrumental music.",
    ),
    "ektaal": TaalDefinition(
        key="ektaal", name="Ektaal", num_matras=12, vibhags=(2, 2, 2, 2, 2, 2),
        sam_matra=1, tali_matras=frozenset({1, 5, 9, 11}), khali_matras=frozenset({3, 7}),
        theka_bols=("Dhin", "Dhin", "Dhage", "Tirakita", "Tu", "Na",
                    "Kat", "Ta", "Dhage", "Tirakita", "Dhin", "Na"),
        bayan_pattern=(1, 1, 0.8, 0.2, 0, 0, 0, 0, 0.8, 0.2, 1, 0),
        default_bpm=80.0, notes="Major 12-matra khayal taal (vilambit & drut).",
    ),
    "jhaptal": TaalDefinition(
        key="jhaptal", name="Jhaptal", num_matras=10, vibhags=(2, 3, 2, 3),
        sam_matra=1, tali_matras=frozenset({1, 3, 8}), khali_matras=frozenset({6}),
        theka_bols=("Dhi", "Na", "Dhi", "Dhi", "Na", "Ti", "Na", "Dhi", "Dhi", "Na"),
        bayan_pattern=(1, 0, 1, 1, 0, 0, 0, 1, 1, 0),
        default_bpm=105.0, notes="Asymmetric 2+3+2+3 classic madhyalaya khayal taal.",
    ),
    "rupak": TaalDefinition(
        key="rupak", name="Rupak", num_matras=7, vibhags=(3, 2, 2),
        sam_matra=1, tali_matras=frozenset({4, 6}), khali_matras=frozenset({1}),
        theka_bols=("Tin", "Tin", "Na", "Dhin", "Na", "Dhin", "Na"),
        bayan_pattern=(0, 0, 0, 1, 0, 1, 0),
        default_bpm=100.0, notes="Unique 7-matra taal where Sam coincides with Khali (Tin Tin Na).",
    ),
    "dadra": TaalDefinition(
        key="dadra", name="Dadra", num_matras=6, vibhags=(3, 3),
        sam_matra=1, tali_matras=frozenset({1}), khali_matras=frozenset({4}),
        theka_bols=("Dha", "Dhin", "Na", "Dha", "Tin", "Na"),
        bayan_pattern=(1, 1, 0, 0.8, 0, 0),
        default_bpm=115.0, notes="Lilting 6-matra taal for light classical, ghazal, and folk.",
    ),
    "keharwa": TaalDefinition(
        key="keharwa", name="Keharwa", num_matras=8, vibhags=(4, 4),
        sam_matra=1, tali_matras=frozenset({1}), khali_matras=frozenset({5}),
        theka_bols=("Dha", "Ge", "Na", "Ti", "Na", "Ka", "Dhin", "Na"),
        bayan_pattern=(1, 0.9, 0, 0, 0, 0, 1, 0),
        default_bpm=110.0, notes="Popular 8-matra taal for bhajans, thumri, ghazal, and folk.",
    ),
    "deepchandi": TaalDefinition(
        key="deepchandi", name="Deepchandi", num_matras=14, vibhags=(3, 4, 3, 4),
        sam_matra=1, tali_matras=frozenset({1, 4, 11}), khali_matras=frozenset({8}),
        theka_bols=("Dha", "Dhin", "-", "Dha", "Dha", "Tin", "-",
                    "Ta", "Tin", "-", "Dha", "Dha", "Dhin", "-"),
        bayan_pattern=(1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0),
        default_bpm=88.0, notes="Graceful 14-matra thumri and hori taal with swinging pauses.",
    ),
    "dhamar": TaalDefinition(
        key="dhamar", name="Dhamar", num_matras=14, vibhags=(5, 2, 3, 4),
        sam_matra=1, tali_matras=frozenset({1, 6, 11}), khali_matras=frozenset({8}),
        theka_bols=("Ka", "Dhi", "Ta", "Dhi", "Ta", "Dha", "-",
                    "Ga", "Ti", "Ta", "Ti", "Ta", "Ta", "-"),
        bayan_pattern=(0.3, 1, 0.2, 1, 0.2, 1, 0, 0.8, 0, 0, 0, 0, 0, 0),
        default_bpm=92.0, notes="Traditional 14-matra pakhawaj taal for Hori Dhamar.",
    ),
    "chautaal": TaalDefinition(
        key="chautaal", name="Chautaal", num_matras=12, vibhags=(2, 2, 2, 2, 2, 2),
        sam_matra=1, tali_matras=frozenset({1, 5, 9, 11}), khali_matras=frozenset({3, 7}),
        theka_bols=("Dha", "Dha", "Din", "Ta", "Kit", "Dha",
                    "Din", "Ta", "Tita", "Kata", "Gadi", "Gana"),
        bayan_pattern=(1, 1, 0.8, 0, 0.2, 1, 0.8, 0, 0.2, 0.2, 0.9, 0.4),
        default_bpm=85.0, notes="Noble 12-matra dhrupad taal played traditionally on pakhawaj.",
    ),
    "jhumra": TaalDefinition(
        key="jhumra", name="Jhumra", num_matras=14, vibhags=(3, 4, 3, 4),
        sam_matra=1, tali_matras=frozenset({1, 4, 11}), khali_matras=frozenset({8}),
        theka_bols=("Dhin", "-", "Dhage", "Tirakita", "Dhin", "Dhin", "Dhage",
                    "Tin", "-", "Tirakita", "Dhin", "Dhin", "Dhage", "Tirakita"),
        bayan_pattern=(1, 0, 0.9, 0.2, 1, 1, 0.9, 0, 0, 0.1, 1, 1, 0.9, 0.2),
        default_bpm=62.0, notes="Slow, majestic 14-matra vilambit khayal taal.",
    ),
    "tilwada": TaalDefinition(
        key="tilwada", name="Tilwada", num_matras=16, vibhags=(4, 4, 4, 4),
        sam_matra=1, tali_matras=frozenset({1, 5, 13}), khali_matras=frozenset({9}),
        theka_bols=("Dha", "Tirakita", "Dhin", "Dhin", "Dha", "Dha", "Tin", "Tin",
                    "Ta", "Tirakita", "Dhin", "Dhin", "Dha", "Dha", "Dhin", "Dhin"),
        bayan_pattern=(1, 0.2, 1, 1, 1, 1, 0, 0, 0, 0.2, 1, 1, 1, 1, 1, 1),
        default_bpm=58.0, notes="Serene slow 16-matra cousin of Teentaal used in vilambit khayal.",
    ),
    "pancham_sawari": TaalDefinition(
        key="pancham_sawari", name="Pancham Sawari", num_matras=15, vibhags=(3, 4, 4, 4),
        sam_matra=1, tali_matras=frozenset({1, 4, 12}), khali_matras=frozenset({8}),
        theka_bols=("Dhi", "Na", "DhiDhi", "Kat", "DhiDhi", "Na", "DhiDhi",
                    "Ti", "Na", "TiTi", "Kat", "DhiDhi", "Na", "DhiDhi", "Na"),
        bayan_pattern=(1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0),
        default_bpm=100.0, notes="Exciting 15-matra asymmetric taal (3+4+4+4).",
    ),
    "ada_chautaal": TaalDefinition(
        key="ada_chautaal", name="Ada Chautaal", num_matras=14, vibhags=(2, 2, 2, 2, 2, 2, 2),
        sam_matra=1, tali_matras=frozenset({1, 3, 7, 11}), khali_matras=frozenset({5, 9, 13}),
        theka_bols=("Dhin", "Tirakita", "Dhi", "Na", "Tu", "Na", "Kat",
                    "Ta", "Tirakita", "Dhi", "Na", "Dhi", "Dhi", "Na"),
        bayan_pattern=(1, 0.2, 1, 0, 0, 0, 0, 0, 0.2, 1, 0, 1, 1, 0),
        default_bpm=95.0, notes="Rhythmic 14-matra khayal taal with 7 two-beat vibhags.",
    ),
    "sooltaal": TaalDefinition(
        key="sooltaal", name="Sooltaal", num_matras=10, vibhags=(2, 2, 2, 2, 2),
        sam_matra=1, tali_matras=frozenset({1, 5, 7}), khali_matras=frozenset({3, 9}),
        theka_bols=("Dha", "Dha", "Din", "Ta", "Kit", "Dha", "Tita", "Kata", "Gadi", "Gana"),
        bayan_pattern=(1, 1, 0.8, 0, 0.2, 1, 0.1, 0.1, 0.9, 0.4),
        default_bpm=110.0, notes="Energetic 10-matra pakhawaj/dhrupad taal.",
    ),
    "teevra": TaalDefinition(
        key="teevra", name="Teevra", num_matras=7, vibhags=(3, 2, 2),
        sam_matra=1, tali_matras=frozenset({1, 4, 6}), khali_matras=frozenset(),
        theka_bols=("Dha", "Din", "Ta", "Tita", "Kata", "Gadi", "Gana"),
        bayan_pattern=(1, 0.8, 0, 0.2, 0.1, 0.9, 0.4),
        default_bpm=115.0, notes="Brisk 7-matra pakhawaj taal with no Khali (3 claps).",
    ),
}

DEFAULT_CUSTOM_TAALS_PATH = Path(__file__).resolve().parent.parent / "models" / "custom_taals.json"


def _normalize_taal_key(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def get_taal(name: str) -> TaalDefinition:
    key = _normalize_taal_key(name)
    if key not in TAALS:
        raise ValueError(f"Unknown taal {name!r}. Available ({len(TAALS)}): {sorted(TAALS)}")
    return TAALS[key]


def search_taals(query: str = "") -> list[TaalDefinition]:
    q = query.strip().lower()
    items = list(TAALS.values())
    if q:
        items = [t for t in items if q in t.name.lower() or q in t.key or q in str(t.num_matras)]
    return sorted(items, key=lambda t: (t.num_matras, t.name))


def add_or_update_taal(taal: TaalDefinition) -> TaalDefinition:
    if sum(taal.vibhags) != taal.num_matras:
        raise ValueError(f"Vibhags {taal.vibhags} must sum to num_matras={taal.num_matras}")
    if len(taal.theka_bols) != taal.num_matras:
        raise ValueError(f"theka_bols length must equal num_matras={taal.num_matras}")
    TAALS[taal.key] = taal
    return taal


def save_custom_taal(taal: TaalDefinition, path: Optional[str | Path] = None) -> Path:
    add_or_update_taal(taal)
    out = Path(path) if path is not None else DEFAULT_CUSTOM_TAALS_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if out.exists():
        try:
            existing = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    raw = asdict(taal)
    raw["tali_matras"] = sorted(taal.tali_matras)
    raw["khali_matras"] = sorted(taal.khali_matras)
    raw["vibhags"] = list(taal.vibhags)
    raw["theka_bols"] = list(taal.theka_bols)
    raw["bayan_pattern"] = list(taal.bayan_pattern)
    raw["layakari"] = list(taal.layakari)
    existing[taal.key] = raw
    out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return out


def load_custom_taals(path: Optional[str | Path] = None) -> int:
    p = Path(path) if path is not None else DEFAULT_CUSTOM_TAALS_PATH
    if not p.exists():
        return 0
    data = json.loads(p.read_text(encoding="utf-8"))
    count = 0
    for key, raw in data.items():
        taal = TaalDefinition(
            key=_normalize_taal_key(raw.get("key", key)),
            name=str(raw["name"]),
            num_matras=int(raw["num_matras"]),
            vibhags=tuple(int(x) for x in raw["vibhags"]),
            sam_matra=int(raw.get("sam_matra", 1)),
            tali_matras=frozenset(int(x) for x in raw.get("tali_matras", [1])),
            khali_matras=frozenset(int(x) for x in raw.get("khali_matras", [])),
            theka_bols=tuple(str(x) for x in raw["theka_bols"]),
            bayan_pattern=tuple(float(x) for x in raw.get("bayan_pattern", [1.0] * int(raw["num_matras"]))),
            default_bpm=float(raw.get("default_bpm", 110.0)),
            layakari=tuple(str(x) for x in raw.get("layakari", ALL_LAYAKARI)),
            notes=str(raw.get("notes", "")),
        )
        add_or_update_taal(taal)
        count += 1
    return count


# Load any saved user-defined custom taals automatically on import
load_custom_taals()
