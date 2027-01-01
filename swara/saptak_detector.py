"""Saptak (octave register) detector relative to the singer's calibrated Sa."""

from __future__ import annotations

import math

from music.swara import format_saptak_symbol

_SAPTAK_LABELS: dict[int, str] = {
    -2: "Ati-Mandra",
    -1: "Mandra",
    0: "Madhya",
    1: "Tara",
    2: "Ati-Taar",
}


class SaptakDetector:
    """Classifies Mandra, Madhya, and Tara saptaks accurately across octave boundaries.

    Uses the unwrapped target position of the nearest swara so that e.g. 1190 cents
    above Sa (just flat of upper Sa) classifies as **Tara Sa (-10 cents)** rather
    than erroneously wrapping to Madhya Sa.
    """

    @staticmethod
    def label_for_index(saptak_index: int) -> str:
        return _SAPTAK_LABELS.get(saptak_index, f"Octave {saptak_index:+d}")

    def detect_from_swara(
        self,
        cents_from_sa: float,
        target_cents: float,
        deviation_cents: float,
    ) -> tuple[int, str]:
        """Return `(saptak_index, saptak_name)` using nearest-swara boundary alignment."""
        unwrapped_target = cents_from_sa - deviation_cents
        saptak_idx = int(round((unwrapped_target - target_cents) / 1200.0))
        return saptak_idx, self.label_for_index(saptak_idx)

    def detect(self, frequency_hz: float, sa_hz: float, boundary_margin_cents: float = 50.0) -> tuple[int, str]:
        """Direct frequency-to-saptak helper relative to `sa_hz`."""
        if frequency_hz <= 0.0 or sa_hz <= 0.0:
            raise ValueError("Both frequency_hz and sa_hz must be positive.")
        cents = 1200.0 * math.log2(frequency_hz / sa_hz)
        # Treat up to `boundary_margin_cents` flat of the next Sa as belonging to that saptak
        saptak_idx = int(math.floor((cents + boundary_margin_cents) / 1200.0))
        return saptak_idx, self.label_for_index(saptak_idx)

    @staticmethod
    def format_symbol(symbol: str, saptak_index: int) -> str:
        return format_saptak_symbol(symbol, saptak_index)
