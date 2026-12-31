"""Renders raga-aware `ImprovisedPhrase` objects through the digital harmonium engine."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

from .improviser import ImprovisedPhrase


def render_improvised_phrase(
    phrase: ImprovisedPhrase,
    engine,
    sample_rate: int = 44100,
    block_size: int = 256,
    tail_s: float = 0.25,
    drone_sa_hz: Optional[float] = None,
) -> np.ndarray:
    """Render an `ImprovisedPhrase` with crisp articulated keys and tapped kan grace notes."""
    total_s = phrase.total_duration_s + tail_s
    total_blocks = int(math.ceil((total_s * sample_rate) / block_size))
    chunks: list[np.ndarray] = []

    # Build flat discrete schedule of (start_s, end_s, key_id, freq_hz, velocity)
    schedule: list[tuple[float, float, int, float, float]] = []
    for ev in phrase.events:
        if ev.kan_key_id is not None and ev.kan_freq_hz is not None and ev.duration_s >= 0.24:
            kan_dur = 0.065
            schedule.append((ev.start_s, ev.start_s + kan_dur, ev.kan_key_id, ev.kan_freq_hz, ev.velocity * 0.80))
            schedule.append((ev.start_s + kan_dur + 0.012, ev.start_s + ev.duration_s, ev.key_id, ev.freq_hz, ev.velocity))
        else:
            schedule.append((ev.start_s, ev.start_s + ev.duration_s, ev.key_id, ev.freq_hz, ev.velocity))

    drone_key = 48
    drone_on = False
    active_key: Optional[int] = None

    for b in range(total_blocks):
        t = (b * block_size) / float(sample_rate)
        if drone_sa_hz is not None:
            if not drone_on and t >= 0.02 and t < phrase.total_duration_s:
                engine.note_on(drone_key, velocity=0.34, freq_hz_override=drone_sa_hz * 0.5)
                drone_on = True
            elif drone_on and t >= phrase.total_duration_s:
                engine.note_off(drone_key)
                drone_on = False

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
    if drone_on:
        engine.note_off(drone_key)
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def render_raga_demo_wav(
    output_path: str | Path,
    phrases: list[ImprovisedPhrase],
    engine,
    sample_rate: int = 44100,
    sa_hz: float = 196.04,
) -> Path:
    """Concatenate several validated raga-aware harmonium phrases with short rests into a WAV."""
    import soundfile as sf

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts: list[np.ndarray] = []
    rest = np.zeros(int(0.45 * sample_rate), dtype=np.float32)
    for i, ph in enumerate(phrases):
        parts.append(
            render_improvised_phrase(ph, engine, sample_rate=sample_rate, drone_sa_hz=sa_hz)
        )
        if i < len(phrases) - 1:
            parts.append(rest)
    audio = np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
    sf.write(str(out), audio, sample_rate)
    return out
