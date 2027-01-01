"""Offline audio renderer for Sam-synchronized tihai demos (harmonium + subtle taal clicks)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

from .generator import TihaiPlan


def _metronome_click(sr: int, freq_hz: float, amp: float, dur: float = 0.055) -> np.ndarray:
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / float(sr)
    return (amp * np.exp(-t * 58.0) * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def render_tihai_demo_wav(
    output_path: str | Path,
    plan: TihaiPlan,
    engine,
    sample_rate: int = 44100,
    block_size: int = 256,
    with_taal_clicks: bool = True,
) -> Path:
    """Render `plan` through the harmonium engine with optional exact beat/Sam guide clicks."""
    import soundfile as sf

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    beat_s = 60.0 / plan.bpm
    # Add 2-beat lead-in before Rep 1 and 2-beat ring after final Sam
    lead_in_s = beat_s * 2.0
    total_s = lead_in_s + plan.total_duration_s + beat_s * 2.0
    total_blocks = int(math.ceil((total_s * sample_rate) / block_size))

    schedule = [
        (
            lead_in_s + n.beat_offset * beat_s,
            lead_in_s + (n.beat_offset + n.duration_matras) * beat_s,
            n.key_id,
            n.freq_hz,
            n.velocity,
        )
        for n in plan.notes
    ]

    chunks: list[np.ndarray] = []
    active_key: Optional[int] = None
    for b in range(total_blocks):
        t = (b * block_size) / float(sample_rate)
        desired = next(
            ((k, hz, vel) for s, e, k, hz, vel in schedule if s <= t < e),
            None,
        )
        desired_key = desired[0] if desired else None
        if desired_key != active_key:
            if active_key is not None:
                engine.note_off(active_key)
            if desired is not None:
                engine.note_on(desired[0], velocity=desired[2], freq_hz_override=desired[1])
            active_key = desired_key
        chunks.append(engine.render(block_size))

    if active_key is not None:
        engine.note_off(active_key)

    audio = np.concatenate(chunks)
    if with_taal_clicks:
        sam_click = _metronome_click(sample_rate, 880.0, 0.34, dur=0.075)
        beat_click = _metronome_click(sample_rate, 520.0, 0.14, dur=0.045)
        final_sam_beat = plan.span_matras
        # Overlay exact matra guide clicks including the exact final Sam strike
        beat_idx = -2
        while beat_idx <= int(round(final_sam_beat)) + 1:
            t_click = lead_in_s + beat_idx * beat_s
            pos = int(round(t_click * sample_rate))
            if 0 <= pos < audio.size:
                click = sam_click if beat_idx == int(round(final_sam_beat)) else beat_click
                end = min(audio.size, pos + click.size)
                audio[pos:end] += click[: end - pos]
            beat_idx += 1
        audio = np.clip(audio, -0.98, 0.98)

    sf.write(str(out), audio, sample_rate)
    return out
