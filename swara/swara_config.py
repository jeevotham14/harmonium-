"""Configuration for Phase 2 Hindustani swara detection and Sa calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

TuningMode = Literal["equal", "just", "custom"]

DEFAULT_SA_CONFIG_PATH = "config/sa_calibration.json"

# Canonical 12-swara table: (symbol, name, swara_type, equal_cents, just_cents)
SWARA_TABLE: tuple[tuple[str, str, str, float, float], ...] = (
    ("S", "Sa", "Shuddha", 0.0, 0.0),
    ("r", "Re", "Komal", 100.0, 111.73),
    ("R", "Re", "Shuddha", 200.0, 203.91),
    ("g", "Ga", "Komal", 300.0, 315.64),
    ("G", "Ga", "Shuddha", 400.0, 386.31),
    ("m", "Ma", "Shuddha", 500.0, 498.04),
    ("M", "Ma", "Tivra", 600.0, 590.22),
    ("P", "Pa", "Shuddha", 700.0, 701.96),
    ("d", "Dha", "Komal", 800.0, 813.69),
    ("D", "Dha", "Shuddha", 900.0, 884.36),
    ("n", "Ni", "Komal", 1000.0, 1017.60),
    ("N", "Ni", "Shuddha", 1100.0, 1088.27),
)


@dataclass(frozen=True)
class SwaraConfig:
    """Tunable settings for swara mapping, saptak classification, tracking, and Sa calibration."""

    tuning: TuningMode = "equal"
    custom_cents: Optional[tuple[float, ...]] = None  # Optional 12-element tuple in [0, 1200)

    # Temporal swara tracking & hysteresis (preserves genuine transitions & continuous Hz)
    hysteresis_cents: float = 18.0       # Extra margin past midpoint before switching swara label
    switch_confirm_frames: int = 2       # Consecutive frames needed to confirm a new swara
    min_confidence: float = 0.60         # Ignore low-confidence pitch estimates
    stability_window: int = 8            # Recent frames used to assess pitch stability
    stable_std_cents: float = 12.0       # <= std_cents => STABLE
    vibrato_std_cents: float = 42.0      # <= std_cents => VIBRATO / ANDOLAN
    glide_vel_cents_per_s: float = 180.0 # >= |velocity| => GLIDING (meend)

    # Sa calibration criteria
    cal_min_frames: int = 18
    cal_min_confidence: float = 0.72
    cal_max_std_cents: float = 35.0
    cal_mad_multiplier: float = 2.5
    cal_min_hz: float = 65.0
    cal_max_hz: float = 600.0
    cal_file: str = DEFAULT_SA_CONFIG_PATH

    extra_metadata: dict[str, str] = field(default_factory=dict)

    def target_cents_table(self) -> tuple[float, ...]:
        """Return the 12 swara target positions in cents [0, 1200)."""
        if self.tuning == "custom":
            if self.custom_cents is None or len(self.custom_cents) != 12:
                raise ValueError("tuning='custom' requires a 12-element custom_cents tuple.")
            return tuple(float(c) % 1200.0 for c in self.custom_cents)
        col = 3 if self.tuning == "equal" else 4
        return tuple(row[col] for row in SWARA_TABLE)
