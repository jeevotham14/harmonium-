"""Configurable Sa (tonic) calibration, validation, and JSON persistence (Phase 2).

Supports:
1. Collecting voiced pitch frames while the singer sustains their preferred Sa.
2. Rejecting unvoiced, out-of-range, and low-confidence measurements.
3. Filtering outliers via median + MAD in log-frequency (cents) space.
4. Verifying pitch stability (`std_cents <= cal_max_std_cents`).
5. Manual confirmation or override in Hz (`'261.63'`) or note name (`'C4'`, `'D#3'`).
6. Saving and reloading the calibrated Sa configuration as JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from music.swara import hz_to_western_note, parse_tonic_spec
from .swara_config import SwaraConfig


@dataclass(frozen=True)
class SaCalibrationResult:
    """Outcome of a Sa calibration attempt or saved profile load."""

    sa_hz: Optional[float]
    note_label: str
    note_cents_off: float
    accepted: bool
    source: str            # 'calibrated', 'manual', 'loaded', or 'rejected'
    sample_count: int
    kept_count: int
    std_cents: float
    confidence: float
    reason: str


class SaCalibrator:
    """Collects stable frames of a sung Sa and persists the tonic setting."""

    def __init__(self, config: Optional[SwaraConfig] = None) -> None:
        self.config = config or SwaraConfig()
        self._samples: list[tuple[float, float]] = []  # (hz, confidence)
        self._rejected_low_conf = 0
        self._rejected_range = 0
        self._current: Optional[SaCalibrationResult] = None

    @property
    def current(self) -> Optional[SaCalibrationResult]:
        return self._current

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def reset(self) -> None:
        self._samples.clear()
        self._rejected_low_conf = 0
        self._rejected_range = 0

    def add_frame(self, frequency_hz: float, confidence: float, is_voiced: bool) -> bool:
        """Ingest one Phase 1 pitch observation. Returns True if accepted into buffer."""
        if not is_voiced or frequency_hz <= 0.0:
            return False
        if confidence < self.config.cal_min_confidence:
            self._rejected_low_conf += 1
            return False
        if not (self.config.cal_min_hz <= frequency_hz <= self.config.cal_max_hz):
            self._rejected_range += 1
            return False
        self._samples.append((float(frequency_hz), float(confidence)))
        return True

    def finalize(self) -> SaCalibrationResult:
        """Compute representative Sa using MAD outlier rejection and stability check."""
        n = len(self._samples)
        if n < self.config.cal_min_frames:
            res = SaCalibrationResult(
                sa_hz=None,
                note_label="---",
                note_cents_off=0.0,
                accepted=False,
                source="rejected",
                sample_count=n,
                kept_count=0,
                std_cents=float("inf"),
                confidence=0.0,
                reason=f"Insufficient stable voiced frames ({n} < {self.config.cal_min_frames}).",
            )
            self._current = res
            return res

        hz_arr = np.array([s[0] for s in self._samples], dtype=np.float64)
        conf_arr = np.array([s[1] for s in self._samples], dtype=np.float64)
        log_hz = 1200.0 * np.log2(hz_arr)
        med_log = float(np.median(log_hz))
        abs_dev = np.abs(log_hz - med_log)
        mad = float(np.median(abs_dev))
        # Use a sensible floor of 8 cents so rock-steady tones don't over-reject slight vibrato
        sigma_rob = max(8.0, 1.4826 * mad)
        keep_mask = abs_dev <= self.config.cal_mad_multiplier * sigma_rob
        kept_log = log_hz[keep_mask]
        kept_conf = conf_arr[keep_mask]

        if kept_log.size < max(6, self.config.cal_min_frames // 2):
            res = SaCalibrationResult(
                sa_hz=None,
                note_label="---",
                note_cents_off=0.0,
                accepted=False,
                source="rejected",
                sample_count=n,
                kept_count=int(kept_log.size),
                std_cents=float(np.std(abs_dev)),
                confidence=0.0,
                reason="Pitch measurements were too scattered to establish a stable Sa.",
            )
            self._current = res
            return res

        std_cents = float(np.std(kept_log))
        if std_cents > self.config.cal_max_std_cents:
            res = SaCalibrationResult(
                sa_hz=None,
                note_label="---",
                note_cents_off=0.0,
                accepted=False,
                source="rejected",
                sample_count=n,
                kept_count=int(kept_log.size),
                std_cents=std_cents,
                confidence=0.0,
                reason=(
                    f"Sung pitch varied too much (std={std_cents:.1f} cents > "
                    f"{self.config.cal_max_std_cents:.1f} cents). Please hold a steady Sa."
                ),
            )
            self._current = res
            return res

        # Confidence-weighted average in log-frequency (cents) space -> geometric mean Hz
        weights = kept_conf / max(float(np.sum(kept_conf)), 1e-12)
        rep_log = float(np.sum(weights * kept_log))
        sa_hz = float(2.0 ** (rep_log / 1200.0))
        note, cents_off = hz_to_western_note(sa_hz)
        stability_score = max(0.0, min(1.0, 1.0 - std_cents / max(self.config.cal_max_std_cents, 1.0)))
        mean_conf = float(np.mean(kept_conf))
        final_conf = float(np.clip(0.55 * mean_conf + 0.45 * stability_score, 0.0, 1.0))

        res = SaCalibrationResult(
            sa_hz=sa_hz,
            note_label=note,
            note_cents_off=float(cents_off),
            accepted=True,
            source="calibrated",
            sample_count=n,
            kept_count=int(kept_log.size),
            std_cents=std_cents,
            confidence=final_conf,
            reason=f"Calibrated Sa={sa_hz:.2f} Hz ({note}, std={std_cents:.1f} cents, {kept_log.size}/{n} frames kept).",
        )
        self._current = res
        return res

    def set_manual(self, spec: str | float) -> SaCalibrationResult:
        """Accept a manual Sa specification as numeric Hz or note name (e.g. 'C#3', '261.63')."""
        sa_hz = float(spec) if isinstance(spec, (int, float)) else parse_tonic_spec(spec)
        if not (20.0 < sa_hz < 2000.0):
            raise ValueError(f"Manual Sa Hz out of valid range: {sa_hz}")
        note, cents_off = hz_to_western_note(sa_hz)
        res = SaCalibrationResult(
            sa_hz=sa_hz,
            note_label=note,
            note_cents_off=float(cents_off),
            accepted=True,
            source="manual",
            sample_count=1,
            kept_count=1,
            std_cents=0.0,
            confidence=1.0,
            reason=f"Manual Sa set to {sa_hz:.2f} Hz ({note}).",
        )
        self._current = res
        return res

    def save(self, path: Optional[str | Path] = None) -> Path:
        """Persist the active accepted Sa calibration to JSON."""
        if self._current is None or not self._current.accepted or self._current.sa_hz is None:
            raise ValueError("No accepted Sa calibration is available to save.")
        out_path = Path(path) if path is not None else Path(self.config.cal_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self._current)
        payload["tuning"] = self.config.tuning
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    def load(self, path: Optional[str | Path] = None) -> SaCalibrationResult:
        """Load a saved Sa calibration JSON file."""
        in_path = Path(path) if path is not None else Path(self.config.cal_file)
        if not in_path.exists():
            raise FileNotFoundError(f"Sa calibration file not found: {in_path}")
        data = json.loads(in_path.read_text(encoding="utf-8"))
        sa_hz = float(data["sa_hz"])
        note, cents_off = hz_to_western_note(sa_hz)
        res = SaCalibrationResult(
            sa_hz=sa_hz,
            note_label=note,
            note_cents_off=float(cents_off),
            accepted=True,
            source="loaded",
            sample_count=int(data.get("sample_count", 0)),
            kept_count=int(data.get("kept_count", 0)),
            std_cents=float(data.get("std_cents", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
            reason=f"Loaded Sa={sa_hz:.2f} Hz ({note}) from {in_path}.",
        )
        self._current = res
        return res
