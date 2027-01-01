"""Offline renderer for the complete Phase 9 performance cycle:

    Mukhda (vocal guide) -> Vocal pause -> AI harmonium improvisation ->
    Mathematically exact Tihai -> Sam -> Resumed Mukhda (vocal guide)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from raga.improviser import RagaImproviser
from raga.raga_definition import symbol_to_hz
from rhythm.taal import get_taal
from tihai.generator import TihaiGenerator, TihaiPlan
from .profile import MukhdaProfile


@dataclass(frozen=True)
class FullFlowDemoReport:
    output_path: Path
    raga_key: str
    taal_key: str
    bpm: float
    sa_hz: float
    total_duration_s: float
    mukhda_notation: str
    improv_notation: str
    tihai_notation: str
    sam_time_s: float
    resumed_mukhda_time_s: float
    tihai_plan: TihaiPlan


def _synth_vocal_note(sr: int, freq_hz: float, dur_s: float, amp: float = 0.28) -> np.ndarray:
    """Simple warm harmonic tone representing a guide vocal track for demo playback."""
    n = max(1, int(round(sr * dur_s)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Gentle natural vibrato & smooth vocal envelope
    vib = 1.0 + 0.004 * np.sin(2.0 * np.pi * 5.2 * t)
    phase = 2.0 * np.pi * np.cumsum(freq_hz * vib) / float(sr)
    sig = (
        0.55 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase + 0.2)
        + 0.12 * np.sin(3.0 * phase + 0.5)
        + 0.05 * np.sin(4.0 * phase)
    )
    atk = min(n // 4, int(0.035 * sr))
    rel = min(n // 3, int(0.060 * sr))
    env = np.ones(n, dtype=np.float64)
    if atk > 1:
        env[:atk] = np.linspace(0.0, 1.0, atk)
    if rel > 1:
        env[-rel:] = np.linspace(1.0, 0.0, rel)
    return (amp * sig * env).astype(np.float32)


def _click(sr: int, freq_hz: float, amp: float, dur_s: float = 0.055) -> np.ndarray:
    n = int(round(sr * dur_s))
    t = np.arange(n, dtype=np.float64) / float(sr)
    return (amp * np.exp(-t * 58.0) * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _overlay(dst: np.ndarray, src: np.ndarray, start_idx: int) -> None:
    if start_idx >= dst.size or src.size == 0:
        return
    s = max(0, start_idx)
    offset = s - start_idx
    end = min(dst.size, start_idx + src.size)
    if end > s:
        dst[s:end] += src[offset : offset + (end - s)]


def render_full_flow_wav(
    output_path: str | Path,
    mukhda: MukhdaProfile,
    engine,
    bpm: float = 110.0,
    sa_hz: float = 196.04,
    sample_rate: int = 44100,
    block_size: int = 256,
    tuning: str = "just",
    with_taal_clicks: bool = True,
    seed: int = 42,
) -> FullFlowDemoReport:
    """Render an audible end-to-end Phase 9 cycle to WAV using the harmonium engine."""
    import soundfile as sf

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    taal = get_taal(mukhda.taal_key)
    beat_s = 60.0 / float(bpm)

    # Cycle timeline (in beats, matra 1 = Sam at beat 0.0):
    # - Mukhda 1 ends on Sam at beat 4.0 (or pickup=len-1 beats before beat 4.0)
    # - Vocalist pauses on beat 5.0 (1 cycle ahead Sam = beat 16.0 -> 12 beats free!)
    # - AI improvisation plays beats 6..9 (after brief pause)
    # - AI tihai starts on beat 9.0 (8 beats to next Sam at beat 17.0 = matra 1!)
    # - Singer resumes mukhda right after Sam (at beat 17.0)!
    lead_beats = 2.0
    mukhda_dur_beats = max(2.0, min(6.0, float(len(mukhda.swara_sequence))))
    mukhda1_start_beat = lead_beats
    mukhda1_end_beat = mukhda1_start_beat + mukhda_dur_beats
    pause_beats = 1.5
    improv_start_beat = mukhda1_end_beat + pause_beats
    # Target the exact next Sam of the 16-beat cycle after improv
    first_sam_beat = lead_beats + mukhda_dur_beats
    next_sam_beat = first_sam_beat + float(taal.num_matras)
    tihai_start_matra = 9  # 8 exact matras remaining to Sam
    tihai_start_beat = next_sam_beat - 8.0
    # Ensure improvisation fits comfortably before tihai starts
    improv_avail_beats = max(2.5, tihai_start_beat - improv_start_beat - 0.25)
    improv_avail_s = improv_avail_beats * beat_s

    improviser = RagaImproviser(raga=mukhda.raga_key, tuning=tuning, seed=seed)
    improv = improviser.generate_response(preceding_phrase=None, window_s=improv_avail_s, sa_hz=sa_hz)

    tihai_gen = TihaiGenerator(raga=mukhda.raga_key, taal=mukhda.taal_key, tuning=tuning)
    tihai_plan = tihai_gen.generate(start_matra=tihai_start_matra, bpm=bpm, sa_hz=sa_hz)

    resumed_start_beat = next_sam_beat
    total_beats = resumed_start_beat + mukhda_dur_beats + 2.0
    total_s = total_beats * beat_s
    total_samples = int(math.ceil(total_s * sample_rate))

    # 1. Build harmonium schedule (improvisation + tihai)
    harm_events: list[tuple[float, float, int, float, float]] = []
    imp_start_s = improv_start_beat * beat_s
    for ev in improv.events:
        s = imp_start_s + ev.start_s
        e = s + ev.duration_s
        # Guarantee zero bleed into tihai Rep 1
        tihai_t0 = tihai_start_beat * beat_s
        if s < tihai_t0 - 0.04:
            harm_events.append((s, min(e, tihai_t0 - 0.04), ev.key_id, ev.freq_hz, ev.velocity))

    tihai_t0 = tihai_start_beat * beat_s
    for n in tihai_plan.notes:
        s = tihai_t0 + n.beat_offset * beat_s
        e = s + n.duration_matras * beat_s
        harm_events.append((s, e, n.key_id, n.freq_hz, n.velocity))

    total_blocks = int(math.ceil(total_samples / float(block_size)))
    chunks: list[np.ndarray] = []
    active_key: Optional[int] = None
    for b in range(total_blocks):
        t = (b * block_size) / float(sample_rate)
        desired = next(((k, hz, vel) for s, e, k, hz, vel in harm_events if s <= t < e), None)
        dk = desired[0] if desired is not None else None
        if dk != active_key:
            if active_key is not None:
                engine.note_off(active_key)
            if desired is not None:
                engine.note_on(desired[0], velocity=desired[2], freq_hz_override=desired[1])
            active_key = dk
        chunks.append(engine.render(block_size))
    if active_key is not None:
        engine.note_off(active_key)

    mix = np.concatenate(chunks)[:total_samples].astype(np.float32)

    # 2. Overlay vocal guide for initial Mukhda and resumed Mukhda after Sam
    for start_beat in (mukhda1_start_beat, resumed_start_beat):
        cursor_s = start_beat * beat_s
        for sym, w in zip(mukhda.swara_sequence, mukhda.normalized_durations):
            d_s = mukhda_dur_beats * beat_s * w
            hz = symbol_to_hz(sym, sa_hz, tuning=tuning)
            tone = _synth_vocal_note(sample_rate, hz, d_s * 0.96, amp=0.26)
            _overlay(mix, tone, int(round(cursor_s * sample_rate)))
            cursor_s += d_s

    # 3. Overlay exact taal/Sam guide clicks
    if with_taal_clicks:
        sam_click = _click(sample_rate, 920.0, 0.34, dur_s=0.075)
        beat_click = _click(sample_rate, 520.0, 0.12, dur_s=0.045)
        sam_indices = {int(round(first_sam_beat)), int(round(next_sam_beat))}
        b_i = 0
        while b_i <= int(total_beats):
            pos = int(round(b_i * beat_s * sample_rate))
            clk = sam_click if b_i in sam_indices else beat_click
            _overlay(mix, clk, pos)
            b_i += 1

    mix = np.clip(mix, -0.98, 0.98)
    sf.write(str(out), mix, sample_rate)

    return FullFlowDemoReport(
        output_path=out,
        raga_key=mukhda.raga_key,
        taal_key=mukhda.taal_key,
        bpm=float(bpm),
        sa_hz=float(sa_hz),
        total_duration_s=round(total_samples / float(sample_rate), 3),
        mukhda_notation=" ".join(mukhda.swara_sequence),
        improv_notation=" ".join(improv.symbols),
        tihai_notation=tihai_plan.format_notation(),
        sam_time_s=round(next_sam_beat * beat_s, 3),
        resumed_mukhda_time_s=round(resumed_start_beat * beat_s, 3),
        tihai_plan=tihai_plan,
    )
