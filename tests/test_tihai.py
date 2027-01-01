"""Mathematical precision and scheduling tests for Phase 8 Tihai Generation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from harmonium.synth import HarmoniumEngine
from raga.raga_definition import strip_saptak
from tihai.generator import TihaiGenerator, available_matras_to_sam
from tihai.renderer import render_tihai_demo_wav
from tihai.scheduler import TihaiScheduler


def test_available_matras_to_sam_teentaal() -> None:
    assert available_matras_to_sam(1, 16) == 16.0
    assert available_matras_to_sam(7, 16) == 10.0
    assert available_matras_to_sam(9, 16) == 8.0
    assert available_matras_to_sam(16, 16) == 1.0


@pytest.mark.parametrize("raga_name", ["yaman", "bhairav", "bhupali"])
@pytest.mark.parametrize("bpm", [60.0, 90.0, 120.0, 150.0])
@pytest.mark.parametrize("start_matra", list(range(1, 17)))
def test_exact_sam_sync_across_all_16_matras_tempos_and_ragas(
    raga_name: str,
    bpm: float,
    start_matra: int,
) -> None:
    gen = TihaiGenerator(raga=raga_name, taal="teentaal", tuning="just")
    plan = gen.generate(start_matra=start_matra, bpm=bpm, sa_hz=196.04)

    # 1. Exact 3 repetitions of the identical melodic palla
    p_len = len(plan.palla_symbols)
    assert len(plan.notes) == 3 * p_len
    for rep in (1, 2, 3):
        rep_syms = tuple(n.symbol for n in plan.notes if n.repetition == rep)
        assert rep_syms == plan.palla_symbols

    # 2. Equal dam rests between Rep 1->2 and Rep 2->3
    rep1_end_beat = plan.notes[p_len - 1].beat_offset + plan.note_duration_matras
    rep2_start_beat = plan.notes[p_len].beat_offset
    rep2_end_beat = plan.notes[2 * p_len - 1].beat_offset + plan.note_duration_matras
    rep3_start_beat = plan.notes[2 * p_len].beat_offset
    gap1 = rep2_start_beat - rep1_end_beat
    gap2 = rep3_start_beat - rep2_end_beat
    assert math.isclose(gap1, plan.dam_matras, abs_tol=1e-8)
    assert math.isclose(gap2, plan.dam_matras, abs_tol=1e-8)
    assert plan.dam_matras >= 0.0

    # 3. EXACT mathematical Sam landing (zero arbitrary delay!)
    expected_sam_beat = available_matras_to_sam(start_matra, 16) + (plan.cycles_spanned - 1) * 16.0
    final_note = plan.notes[-1]
    assert final_note.is_final_sam is True
    assert strip_saptak(final_note.symbol) == "S"
    assert math.isclose(final_note.beat_offset, expected_sam_beat, abs_tol=1e-9)

    # Verify wall-clock final onset matches exact matra span * beat_duration
    sched = TihaiScheduler()
    sched.schedule(plan, start_time_s=10.0, bpm=bpm)
    expected_sam_time_s = 10.0 + expected_sam_beat * (60.0 / bpm)
    assert math.isclose(sched.state.target_sam_time_s or 0.0, expected_sam_time_s, abs_tol=1e-9)

    # 4. 100% raga rule validity
    assert plan.validation.valid is True, f"{raga_name} m={start_matra} @{bpm}: {plan.validation.violations}"


def test_scheduler_adapts_tempo_and_hits_live_sam() -> None:
    gen = TihaiGenerator("yaman", "teentaal")
    plan = gen.generate(start_matra=7, bpm=100.0, sa_hz=196.04)
    sched = TihaiScheduler(adapt_bpm_threshold=1.5, cancel_bpm_jump_ratio=0.35)
    sched.schedule(plan, start_time_s=0.0, bpm=100.0)
    old_sam = sched.state.target_sam_time_s
    assert old_sam is not None

    # Play first few notes up to t=1.2s
    emitted = sched.poll(1.2)
    assert len(emitted) >= 2
    assert sched.state.status == "PLAYING"

    # Tabla accelerates to 116 BPM with a known new live Sam target
    new_sam = old_sam - 0.55
    adapted = sched.adapt_tempo(116.0, now_s=1.2, live_target_sam_time_s=new_sam)
    assert adapted is True
    assert sched.state.status == "ADAPTED"
    assert sched.state.adapt_count == 1
    assert math.isclose(sched.state.target_sam_time_s or 0.0, new_sam, abs_tol=1e-6)

    # Polling through new Sam emits the final Sam note cleanly and marks COMPLETED
    rest = sched.poll(new_sam + 0.01)
    assert any(ev.is_final_sam for ev in rest)
    assert sched.state.status == "COMPLETED"


def test_scheduler_cancels_on_extreme_tempo_jump_or_vocalist_resume() -> None:
    gen = TihaiGenerator("yaman", "teentaal")
    plan = gen.generate(start_matra=7, bpm=100.0, sa_hz=196.04)

    sched1 = TihaiScheduler(cancel_bpm_jump_ratio=0.30)
    sched1.schedule(plan, start_time_s=0.0, bpm=100.0)
    assert sched1.adapt_tempo(160.0, now_s=0.5) is False
    assert sched1.state.status == "CANCELLED"
    assert sched1.poll(100.0) == []

    sched2 = TihaiScheduler()
    sched2.schedule(plan, start_time_s=0.0, bpm=100.0)
    sched2.cancel("vocalist_resumed")
    assert sched2.state.status == "CANCELLED"
    assert sched2.poll(100.0) == []


def test_render_tihai_demo_wav_clean(tmp_path: Path) -> None:
    gen = TihaiGenerator("yaman", "teentaal", tuning="just")
    plan = gen.generate(start_matra=7, bpm=110.0, sa_hz=196.04)
    eng = HarmoniumEngine(sample_rate=44100, register="coupled_bm", volume=0.72)
    out = render_tihai_demo_wav(tmp_path / "tihai.wav", plan, eng, with_taal_clicks=True)
    assert out.exists() and out.stat().st_size > 200_000
