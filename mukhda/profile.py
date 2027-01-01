"""Mukhda representation, melodic/rhythmic structure analysis, and recording/notation loaders.

A *mukhda* is the recurring refrain of a Hindustani composition (bandish/gat) that leads
into **Sam** (matra 1 of the taal cycle). This module lets the vocalist:
- Provide a mukhda manually using canonical swara notation (e.g. `".N R G R S"`).
- Learn a mukhda directly from a live `VocalPhrase` (+ optional continuous pitch contour).
- Learn a mukhda from a recorded vocal audio file (`.wav`, `.flac`, `.mp3`, `.m4a`).
- Persist and reload learned mukhdas as human-readable JSON.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from accompaniment.phrase_detector import VocalPhrase
from music.swara import SWARA_DEFINITIONS
from pitch.trajectory import TrajectoryPoint
from raga.raga_definition import split_saptak, strip_saptak, symbol_to_cents
from rhythm.taal import get_taal

_VALID_SWARAS = frozenset(d[0] for d in SWARA_DEFINITIONS)


def normalize_swara_token(token: str) -> str:
    """Validate and normalize a single swara notation token like `'.N'`, `'G'`, `\"S'\"`."""
    t = token.strip()
    if not t:
        raise ValueError("Empty swara token in mukhda notation")
    base, saptak = split_saptak(t)
    if base not in _VALID_SWARAS:
        raise ValueError(f"Unknown swara symbol {token!r}")
    prefix = "." * abs(saptak) if saptak < 0 else ""
    suffix = "'" * saptak if saptak > 0 else ""
    return f"{prefix}{base}{suffix}"


def compress_swaras(symbols: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Collapse consecutive duplicate swara tokens while keeping movement order."""
    out: list[str] = []
    for sym in symbols:
        if not sym:
            continue
        if not out or out[-1] != sym:
            out.append(sym)
    return tuple(out)


def filter_transient_swaras(
    symbols: tuple[str, ...] | list[str],
    swara_dwell_ms: dict[str, float],
    duration_s: float,
    min_dwell_ms: float = 55.0,
) -> tuple[str, ...]:
    """Remove ultra-short sliding-window transition blips from a swara skeleton.

    Only drops tokens shorter than `min_dwell_ms` when the phrase is long enough and
    contains sustained notes (`>= 150 ms`), leaving real ornaments/short phrases intact.
    """
    seq = compress_swaras(symbols)
    if len(seq) <= 3 or duration_s < 0.6:
        return seq
    max_dwell = max((float(swara_dwell_ms.get(s, 0.0)) for s in seq), default=0.0)
    if max_dwell < 150.0:
        return seq
    filtered = [s for s in seq if float(swara_dwell_ms.get(s, 120.0)) >= min_dwell_ms]
    if len(filtered) >= 2:
        return compress_swaras(filtered)
    return seq


def _compute_interval_deltas(cents_seq: tuple[float, ...]) -> tuple[float, ...]:
    if len(cents_seq) < 2:
        return ()
    return tuple(round(cents_seq[i] - cents_seq[i - 1], 2) for i in range(1, len(cents_seq)))


@dataclass(frozen=True)
class MukhdaStructure:
    """Analytical summary of a mukhda's melodic and rhythmic shape."""

    note_count: int
    unique_swaras: tuple[str, ...]
    start_swara: str
    end_swara: str
    sam_swara: str
    sam_index: int
    lowest_cents: float
    highest_cents: float
    melodic_range_cents: float
    contour_direction: str              # 'ascending', 'descending', 'arch', 'valley', 'level'
    total_duration_s: float
    pickup_matras: float
    expected_start_matra: Optional[int] # 1..num_matras in taal (None if no taal)
    notes_per_second: float
    dominant_swara: str
    interval_deltas_cents: tuple[float, ...]
    has_continuous_contour: bool


@dataclass
class MukhdaProfile:
    """Learned or manually provided mukhda template."""

    swara_sequence: tuple[str, ...]
    cents_sequence: tuple[float, ...]          # Unquantized relative cents from Sa per compressed note
    normalized_durations: tuple[float, ...]    # Relative rhythmic weights summing to 1.0
    duration_s: float
    raga_key: str = "yaman"
    taal_key: str = "teentaal"
    sam_index: int = -1                        # Index into swara_sequence landing on Sam (-1 = last note)
    pickup_matras: float = 0.0                 # Beats sung before Sam (0.0 if unknown / starts on Sam)
    bpm_at_learn: Optional[float] = None
    sa_hz_at_learn: Optional[float] = None
    name: str = "mukhda"
    source: str = "manual"                     # 'manual', 'learned_phrase', 'learned_wav'
    learning_count: int = 1
    contour_samples_cents: tuple[float, ...] = field(default_factory=tuple)  # Downsampled voiced contour

    def __post_init__(self) -> None:
        if not self.swara_sequence:
            raise ValueError("MukhdaProfile requires at least 1 swara")
        n = len(self.swara_sequence)
        if len(self.cents_sequence) != n:
            raise ValueError(
                f"cents_sequence length ({len(self.cents_sequence)}) must match swara_sequence ({n})"
            )
        if len(self.normalized_durations) != n:
            raise ValueError(
                f"normalized_durations length ({len(self.normalized_durations)}) must match swara_sequence ({n})"
            )
        total_w = sum(self.normalized_durations)
        if total_w <= 0.0:
            self.normalized_durations = tuple(1.0 / n for _ in range(n))
        elif abs(total_w - 1.0) > 1e-4:
            self.normalized_durations = tuple(w / total_w for w in self.normalized_durations)
        if self.sam_index < 0:
            self.sam_index = max(0, n + self.sam_index)
        self.sam_index = min(max(0, self.sam_index), n - 1)

    @property
    def sam_swara(self) -> str:
        return self.swara_sequence[self.sam_index]

    @property
    def start_swara(self) -> str:
        return self.swara_sequence[0]

    @property
    def end_swara(self) -> str:
        return self.swara_sequence[-1]

    @property
    def interval_deltas_cents(self) -> tuple[float, ...]:
        return _compute_interval_deltas(self.cents_sequence)

    @classmethod
    def from_notation(
        cls,
        notation: str,
        raga_key: str = "yaman",
        taal_key: str = "teentaal",
        tuning: str = "just",
        bpm: Optional[float] = 110.0,
        note_durations_beats: Optional[list[float]] = None,
        sam_index: int = -1,
        name: str = "mukhda",
        sa_hz: Optional[float] = None,
    ) -> "MukhdaProfile":
        """Create a `MukhdaProfile` from notation such as `'.N R G R S'` or `'G R S'`."""
        raw_tokens = [tok for tok in notation.replace(",", " ").replace("-", " ").split() if tok.strip()]
        if not raw_tokens:
            raise ValueError("Mukhda notation cannot be empty")
        swaras = tuple(normalize_swara_token(t) for t in raw_tokens)
        n = len(swaras)
        cents = tuple(round(symbol_to_cents(s, tuning=tuning), 2) for s in swaras)

        if note_durations_beats is not None:
            if len(note_durations_beats) != n:
                raise ValueError(
                    f"note_durations_beats length ({len(note_durations_beats)}) must match note count ({n})"
                )
            durs = [max(0.05, float(d)) for d in note_durations_beats]
        else:
            # Give slight natural weight to the final Sam landing note
            durs = [1.0 if i < n - 1 else 1.5 for i in range(n)]

        total_beats = sum(durs)
        norm_durs = tuple(round(d / total_beats, 4) for d in durs)
        eff_bpm = float(bpm) if (bpm is not None and bpm > 0.0) else None
        dur_s = total_beats * (60.0 / eff_bpm) if eff_bpm else total_beats * 0.5

        resolved_sam_idx = n + sam_index if sam_index < 0 else sam_index
        resolved_sam_idx = min(max(0, resolved_sam_idx), n - 1)
        # Pickup matras = total beats sung strictly BEFORE the Sam note onset
        pickup_matras = float(sum(durs[:resolved_sam_idx]))

        return cls(
            swara_sequence=swaras,
            cents_sequence=cents,
            normalized_durations=norm_durs,
            duration_s=round(dur_s, 3),
            raga_key=raga_key,
            taal_key=taal_key,
            sam_index=resolved_sam_idx,
            pickup_matras=round(pickup_matras, 3),
            bpm_at_learn=eff_bpm,
            sa_hz_at_learn=sa_hz,
            name=name,
            source="manual",
            learning_count=1,
            contour_samples_cents=cents,
        )

    @classmethod
    def from_vocal_phrase(
        cls,
        phrase: VocalPhrase,
        raga_key: str = "yaman",
        taal_key: str = "teentaal",
        tuning: str = "just",
        bpm: Optional[float] = None,
        sa_hz: Optional[float] = None,
        trajectory_points: Optional[list[TrajectoryPoint]] = None,
        sam_index: int = -1,
        name: str = "learned_mukhda",
        source: str = "learned_phrase",
    ) -> "MukhdaProfile":
        """Learn a `MukhdaProfile` from a completed `VocalPhrase` (and optional contour)."""
        raw_seq = compress_swaras(phrase.swara_sequence)
        if not raw_seq:
            raise ValueError("Cannot learn mukhda from an empty VocalPhrase")

        # Validate/normalize swara tokens safely (skip unknown tokens if any)
        valid_seq: list[str] = []
        for s in raw_seq:
            try:
                valid_seq.append(normalize_swara_token(s))
            except ValueError:
                continue
        if not valid_seq:
            raise ValueError("No valid Hindustani swaras found in phrase")
        swaras = filter_transient_swaras(valid_seq, phrase.swara_dwell_ms, phrase.duration_s)

        # Extract unquantized cents contour inside [phrase.start_s, phrase.end_s]
        contour_pts: list[float] = []
        if trajectory_points:
            for pt in trajectory_points:
                if (
                    pt.voiced
                    and pt.smoothed_cents_from_sa is not None
                    and phrase.start_s - 1e-3 <= pt.timestamp_s <= phrase.end_s + 1e-3
                ):
                    contour_pts.append(round(float(pt.smoothed_cents_from_sa), 2))

        # Downsample continuous contour to at most 48 points for compact fast DTW
        if len(contour_pts) > 48:
            step = (len(contour_pts) - 1) / 47.0
            contour_sampled = tuple(contour_pts[int(round(i * step))] for i in range(48))
        else:
            contour_sampled = tuple(contour_pts)

        # Estimate unquantized cents per note from dwell/symbol map
        cents_list: list[float] = []
        for sym in swaras:
            c = symbol_to_cents(sym, tuning=tuning)
            if trajectory_points:
                matched = [
                    float(pt.smoothed_cents_from_sa)
                    for pt in trajectory_points
                    if (
                        pt.voiced
                        and pt.display_symbol == sym
                        and pt.smoothed_cents_from_sa is not None
                        and phrase.start_s - 1e-3 <= pt.timestamp_s <= phrase.end_s + 1e-3
                    )
                ]
                if matched:
                    matched.sort()
                    c = matched[len(matched) // 2]
            cents_list.append(round(c, 2))

        # Rhythmic proportions from measured swara dwell times
        dwells = [max(25.0, float(phrase.swara_dwell_ms.get(sym, 120.0))) for sym in swaras]
        tot = sum(dwells)
        norm_durs = tuple(round(d / tot, 4) for d in dwells)
        dur_s = max(0.25, float(phrase.duration_s))

        resolved_sam_idx = len(swaras) + sam_index if sam_index < 0 else sam_index
        resolved_sam_idx = min(max(0, resolved_sam_idx), len(swaras) - 1)

        if bpm is not None and bpm > 0.0:
            pickup_s = dur_s * sum(norm_durs[:resolved_sam_idx])
            pickup_matras = pickup_s * (bpm / 60.0)
        else:
            pickup_matras = 0.0

        return cls(
            swara_sequence=swaras,
            cents_sequence=tuple(cents_list),
            normalized_durations=norm_durs,
            duration_s=round(dur_s, 3),
            raga_key=raga_key,
            taal_key=taal_key,
            sam_index=resolved_sam_idx,
            pickup_matras=round(pickup_matras, 3),
            bpm_at_learn=float(bpm) if (bpm and bpm > 0.0) else None,
            sa_hz_at_learn=float(sa_hz) if (sa_hz and sa_hz > 0.0) else None,
            name=name,
            source=source,
            learning_count=1,
            contour_samples_cents=contour_sampled if contour_sampled else tuple(cents_list),
        )


def analyze_mukhda_structure(
    profile: MukhdaProfile,
    taal_key: Optional[str] = None,
) -> MukhdaStructure:
    """Analyze a mukhda's melodic range, direction, pickup placement, and rhythmic density."""
    cents = profile.cents_sequence
    low_c = min(cents)
    high_c = max(cents)
    span_c = high_c - low_c

    # Classify overall melodic contour shape
    mid_idx = len(cents) // 2
    peak_idx = cents.index(high_c)
    trough_idx = cents.index(low_c)
    net_delta = cents[-1] - cents[0]
    if span_c < 90.0:
        direction = "level"
    elif 0 < peak_idx < len(cents) - 1 and (high_c - cents[0]) > 120.0 and (high_c - cents[-1]) > 120.0:
        direction = "arch"
    elif 0 < trough_idx < len(cents) - 1 and (cents[0] - low_c) > 120.0 and (cents[-1] - low_c) > 120.0:
        direction = "valley"
    elif net_delta > 60.0:
        direction = "ascending"
    elif net_delta < -60.0:
        direction = "descending"
    else:
        direction = "arch" if peak_idx >= mid_idx else "valley"

    # Dominant swara by rhythmic weight
    weight_by_swara: dict[str, float] = {}
    for sym, w in zip(profile.swara_sequence, profile.normalized_durations):
        base = strip_saptak(sym)
        weight_by_swara[base] = weight_by_swara.get(base, 0.0) + w
    dominant = max(weight_by_swara.items(), key=lambda kv: kv[1])[0]

    use_taal = taal_key or profile.taal_key
    expected_start_matra: Optional[int] = None
    if use_taal:
        try:
            taal = get_taal(use_taal)
            pickup_int = int(round(profile.pickup_matras))
            if pickup_int == 0:
                expected_start_matra = 1
            else:
                expected_start_matra = ((taal.num_matras - pickup_int) % taal.num_matras) + 1
        except Exception:
            expected_start_matra = None

    unique_swaras = tuple(dict.fromkeys(profile.swara_sequence))
    nps = len(profile.swara_sequence) / max(profile.duration_s, 0.1)

    return MukhdaStructure(
        note_count=len(profile.swara_sequence),
        unique_swaras=unique_swaras,
        start_swara=profile.start_swara,
        end_swara=profile.end_swara,
        sam_swara=profile.sam_swara,
        sam_index=profile.sam_index,
        lowest_cents=round(low_c, 2),
        highest_cents=round(high_c, 2),
        melodic_range_cents=round(span_c, 2),
        contour_direction=direction,
        total_duration_s=round(profile.duration_s, 3),
        pickup_matras=round(profile.pickup_matras, 3),
        expected_start_matra=expected_start_matra,
        notes_per_second=round(nps, 2),
        dominant_swara=dominant,
        interval_deltas_cents=profile.interval_deltas_cents,
        has_continuous_contour=len(profile.contour_samples_cents) > len(profile.swara_sequence),
    )


def learn_mukhda_from_wav(
    wav_path: str | Path,
    cfg,
    raga_key: Optional[str] = None,
    taal_key: Optional[str] = None,
    bpm: Optional[float] = None,
    sam_index: int = -1,
    name: Optional[str] = None,
) -> MukhdaProfile:
    """Analyze a vocal recording through Phases 1-5 and learn its `MukhdaProfile`."""
    from audio.replay import analyze_vocal_file

    result = analyze_vocal_file(wav_path, cfg)
    sa_hz = result.tonic.sa_hz
    if sa_hz is None:
        raise ValueError(f"Could not detect tonic (Sa) from {wav_path}; pass --tonic explicitly.")

    voiced_pts = [p for p in result.points if p.voiced and p.display_symbol]
    if not voiced_pts:
        raise ValueError(f"No voiced vocal pitch frames detected in {wav_path}")

    # Prefer the longest detected VocalPhrase; otherwise build one from all voiced points
    if result.phrases:
        phrase = max(result.phrases, key=lambda ph: (len(ph.swara_sequence), ph.duration_s))
    else:
        raw_swaras = [p.display_symbol for p in voiced_pts if p.display_symbol]
        hop_ms = (cfg.pitch.hop_size / float(cfg.audio.sample_rate)) * 1000.0
        dwell: dict[str, float] = {}
        for s in raw_swaras:
            dwell[s] = dwell.get(s, 0.0) + hop_ms
        cents_vals = [
            p.smoothed_cents_from_sa for p in voiced_pts if p.smoothed_cents_from_sa is not None
        ]
        comp = compress_swaras(raw_swaras)
        phrase = VocalPhrase(
            phrase_id=1,
            start_s=voiced_pts[0].timestamp_s,
            end_s=voiced_pts[-1].timestamp_s,
            duration_s=max(0.25, voiced_pts[-1].timestamp_s - voiced_pts[0].timestamp_s),
            swara_sequence=comp,
            start_swara=comp[0],
            end_swara=comp[-1],
            min_cents=min(cents_vals) if cents_vals else 0.0,
            max_cents=max(cents_vals) if cents_vals else 0.0,
            swara_dwell_ms={k: round(v, 1) for k, v in dwell.items()},
            end_cents_from_sa=voiced_pts[-1].smoothed_cents_from_sa,
            end_deviation_cents=voiced_pts[-1].deviation_cents,
            end_velocity_cents_per_s=abs(voiced_pts[-1].velocity_cents_per_s),
            ended_on_nyasa=True,
            ornaments=tuple(result.ornaments),
            pause_kind_after="handoff",
            handoff_confidence=1.0,
        )

    use_raga = raga_key or cfg.raga.name
    use_taal = taal_key or cfg.taal.name
    use_name = name or Path(wav_path).stem
    return MukhdaProfile.from_vocal_phrase(
        phrase,
        raga_key=use_raga,
        taal_key=use_taal,
        tuning=cfg.music.tuning,
        bpm=bpm,
        sa_hz=sa_hz,
        trajectory_points=result.points,
        sam_index=sam_index,
        name=use_name,
        source="learned_wav",
    )


def save_mukhda(profile: MukhdaProfile, path: str | Path) -> Path:
    """Save a `MukhdaProfile` to JSON for reuse across sessions."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(profile)
    # Convert tuples cleanly to lists for readable JSON
    for k, v in list(data.items()):
        if isinstance(v, tuple):
            data[k] = list(v)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out


def load_mukhda(path: str | Path) -> MukhdaProfile:
    """Load a `MukhdaProfile` from JSON."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return MukhdaProfile(
        swara_sequence=tuple(raw["swara_sequence"]),
        cents_sequence=tuple(float(x) for x in raw["cents_sequence"]),
        normalized_durations=tuple(float(x) for x in raw["normalized_durations"]),
        duration_s=float(raw["duration_s"]),
        raga_key=str(raw.get("raga_key", "yaman")),
        taal_key=str(raw.get("taal_key", "teentaal")),
        sam_index=int(raw.get("sam_index", -1)),
        pickup_matras=float(raw.get("pickup_matras", 0.0)),
        bpm_at_learn=float(raw["bpm_at_learn"]) if raw.get("bpm_at_learn") is not None else None,
        sa_hz_at_learn=float(raw["sa_hz_at_learn"]) if raw.get("sa_hz_at_learn") is not None else None,
        name=str(raw.get("name", p.stem)),
        source=str(raw.get("source", "manual")),
        learning_count=int(raw.get("learning_count", 1)),
        contour_samples_cents=tuple(float(x) for x in raw.get("contour_samples_cents", ())),
    )
