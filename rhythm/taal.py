"""Hindustani taal definitions (starting with Teentaal; extensible to other taals)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaalDefinition:
    key: str
    name: str
    num_matras: int
    vibhags: tuple[int, ...]             # Beat lengths of each vibhag (sum == num_matras)
    sam_matra: int                       # 1-indexed (always 1)
    tali_matras: frozenset[int]          # 1-indexed clap matras (including Sam)
    khali_matras: frozenset[int]         # 1-indexed wave/open matras
    theka_bols: tuple[str, ...]          # Canonical theka syllables (length == num_matras)
    bayan_pattern: tuple[float, ...]     # Expected bass-drum (bayan) presence [0..1] per matra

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


TAALS: dict[str, TaalDefinition] = {
    "teentaal": TaalDefinition(
        key="teentaal",
        name="Teentaal",
        num_matras=16,
        vibhags=(4, 4, 4, 4),
        sam_matra=1,
        tali_matras=frozenset({1, 5, 13}),
        khali_matras=frozenset({9}),
        theka_bols=(
            "Dha", "Dhin", "Dhin", "Dha",
            "Dha", "Dhin", "Dhin", "Dha",
            "Dha", "Tin", "Tin", "Ta",
            "Ta", "Dhin", "Dhin", "Dha",
        ),
        # Classic Teentaal bayan (bass) signature: matras 10-13 ("Tin Tin Ta | Ta") are dry khali!
        bayan_pattern=(
            1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0,
            0.9, 0.0, 0.0, 0.0,
            0.0, 1.0, 1.0, 1.0,
        ),
    ),
}


def get_taal(name: str) -> TaalDefinition:
    key = name.strip().lower()
    if key not in TAALS:
        raise ValueError(f"Unknown taal {name!r}. Supported taals: {sorted(TAALS)}")
    return TAALS[key]
