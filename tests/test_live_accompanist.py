"""Tests for simultaneous live accompaniment (`LiveAccompanist`) & `RealtimeAudioEngine`."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from accompaniment.live_accompanist import LiveAccompanist
from accompaniment.realtime_runner import RealtimeAudioEngine
from accompaniment.session import AccompanistSession
from audio.ring_buffer import SPSCRingBuffer
from config.settings import load_config
from harmonium.synth import HarmoniumEngine
from pitch.trajectory import TrajectoryPoint
from raga.raga_definition import get_raga, strip_saptak, symbol_to_hz
from rhythm.taal_tracker import TaalState


class _FakeCapture:
    """Minimal non-hardware dual capture stub for thread concurrency tests."""

    def __init__(self, sr: int = 44100) -> None:
        self.singer_only = False
        self.singer_buffer = SPSCRingBuffer(sr * 2)
        self.tabla_buffer = SPSCRingBuffer(sr * 2)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def diagnostics(self):
        return None


def _pt(t: float, hz: float, sa_hz: float = 196.04, vel_c_s: float = 0.0, sym: str = "S", voiced: bool = True) -> TrajectoryPoint:
    cents = 1200.0 * math.log2(hz / sa_hz) if (voiced and hz > 0) else None
    return TrajectoryPoint(
        timestamp_s=t,
        voiced=voiced,
        confidence=0.92 if voiced else 0.0,
        raw_f0_hz=hz if voiced else 0.0,
        smoothed_f0_hz=hz if voiced else 0.0,
        sa_hz=sa_hz,
        raw_cents_from_sa=cents,
        smoothed_cents_from_sa=cents,
        velocity_cents_per_s=vel_c_s,
        swara=None,
        display_symbol=sym if voiced else None,
        deviation_cents=0.0 if voiced else None,
    )


def _taal(marker: str, matra: int = 1) -> TaalState:
    return TaalState(
        taal_name="Teentaal",
        num_matras=16,
        locked=True,
        estimated_bpm=120.0,
        tempo_confidence=0.95,
        current_matra=matra,
        vibhag=1,
        beat_phase=0.0,
        marker=marker,
        expected_bol="Dha",
        sam_confidence=0.90,
        matras_until_sam=0 if matra == 1 else (17 - matra),
        time_to_next_sam_s=0.0 if matra == 1 else 2.0,
        cycle_count=2,
        stroke_count=32,
    )


def test_simultaneous_melody_following_no_waiting_and_no_autotune() -> None:
    """Mode A must play immediately WHILE singing and preserve continuous off-grid glide."""
    eng = HarmoniumEngine(sample_rate=44100, volume=0.6)
    acc = LiveAccompanist(eng, mode="melody_following", raga="yaman", tonic_hz=196.04, onset_confirm_frames=2)

    # Singer slides continuously between Sa (196.04) and Pa (294.06) — NEVER stops singing!
    freqs = np.linspace(196.04, 294.06, 40)
    emitted_hz: list[float] = []
    for i, hz in enumerate(freqs):
        st = acc.update(_pt(i * 0.01, float(hz), vel_c_s=280.0))
        if st.lead_note_hz > 25.0:
            emitted_hz.append(st.lead_note_hz)
        out = eng.render(256)
        assert np.isfinite(out).all()

    # Must begin sounding almost immediately (on frame #2, ~10ms!) without waiting for silence
    assert len(emitted_hz) >= 38
    # Must contain intermediate unquantized frequencies (NOT snapped to discrete equal-tempered keys!)
    mid = emitted_hz[len(emitted_hz) // 2]
    assert 225.0 < mid < 265.0
    assert acc.status.melodic_direction == "ascending"


def test_intelligent_accompaniment_raga_support_and_taal_dynamics() -> None:
    """Mode B must respect raga, emit non-duplicate support + drone, and react to Sam/Khali."""
    eng = HarmoniumEngine(sample_rate=44100, volume=0.6)
    acc = LiveAccompanist(
        eng,
        mode="intelligent_accompaniment",
        raga="yaman",
        tonic_hz=196.04,
        enable_drone=True,
        onset_confirm_frames=2,
    )
    yaman = get_raga("yaman")

    # Sing an OFF-RAGA pitch (shuddha Ma 'm' = 4/3 * Sa, which is varjit in Yaman!)
    varjit_ma_hz = symbol_to_hz("m", 196.04)
    st_varjit = None
    for i in range(5):
        st_varjit = acc.update(_pt(i * 0.02, varjit_ma_hz, sym="m"), taal_state=_taal("SAM", 1))
    assert st_varjit is not None
    # Projected onto an allowed Yaman swara (G or M, NEVER varjit 'm'!)
    assert st_varjit.current_swara is not None
    assert strip_saptak(st_varjit.current_swara) in yaman.allowed_swaras
    assert st_varjit.drone_active

    # Hold Vadi Ga ('G') across Sam -> must add non-duplicate support note!
    ga_hz = symbol_to_hz("G", 196.04)
    statuses = []
    for i in range(18):
        statuses.append(acc.update(_pt(0.2 + i * 0.02, ga_hz, sym="G"), taal_state=_taal("SAM", 1)))
    assert any(s.support_swara is not None for s in statuses)
    assert any(strip_saptak(s.support_swara) != "G" for s in statuses if s.support_swara)
    assert statuses[-1].taal_accent == "SAM"

    # Switch to Khali -> softer dynamic accent
    st_khali = acc.update(_pt(0.60, ga_hz, sym="G"), taal_state=_taal("KHALI", 9))
    assert st_khali.taal_accent == "KHALI"

    # Fast meend glide preserves continuous pitch movement ('ornament_shadow')
    st_orn = acc.update(_pt(0.62, symbol_to_hz("M", 196.04), vel_c_s=520.0, sym="M"), taal_state=_taal("", 10))
    assert st_orn.action == "ornament_shadow"

    # Ensure real audio is actively produced while singing
    block = eng.render(512)
    assert float(np.max(np.abs(block))) > 0.02


def test_realtime_worker_thread_concurrent_and_ui_isolated() -> None:
    """Dedicated DSP worker keeps processing continuously even when UI thread stalls."""
    cfg = load_config()
    cfg.harmonium.enabled = True
    cfg.harmonium.accompaniment_mode = "intelligent_accompaniment"
    cfg.music.tonic_hz = 196.04
    sr = cfg.audio.sample_rate
    eng = HarmoniumEngine(sample_rate=sr, volume=0.55)
    session = AccompanistSession(cfg, engine=eng, enable_harmonium_control=True)
    cap = _FakeCapture(sr)

    worker = RealtimeAudioEngine(capture=cap, session=session, harmonium_output=None, poll_interval_s=0.002)
    worker.start(start_hardware=False)
    try:
        # Producer feeds 0.6s of continuous vocal audio in real-time-sized chunks
        # while the "UI thread" simulates a heavy stall
        t = np.arange(int(0.6 * sr), dtype=np.float64) / sr
        vocal = (0.35 * np.sin(2.0 * np.pi * 246.94 * t) + 0.15 * np.sin(2.0 * np.pi * 493.88 * t)).astype(np.float32)
        for s in range(0, vocal.size, 512):
            cap.singer_buffer.write(vocal[s : s + 512], timestamp=time.perf_counter())
        # Simulate slow UI redraw stall (150 ms) — worker thread MUST keep draining concurrently!
        time.sleep(0.18)

        snap = worker.latest_snapshot()
        stats = worker.worker_stats()
        assert snap is not None
        assert stats.iterations > 0
        assert stats.last_error is None
        assert cap.singer_buffer.stats().overrun_count == 0
        assert snap.live_accompaniment is not None
        assert snap.live_accompaniment.active
        assert snap.harmonium_owner == "live_sathi"
    finally:
        worker.stop(stop_hardware=False)
    assert not worker.running


def test_feedback_chatter_suppression_and_anti_squeal_register() -> None:
    """Alternating speaker-to-mic jumps (98 Hz <-> 712 Hz) must mute instead of shrieking."""
    eng = HarmoniumEngine(sample_rate=44100, volume=0.6)
    acc = LiveAccompanist(eng, mode="intelligent_accompaniment", raga="yaman", tonic_hz=196.04, onset_confirm_frames=1)

    statuses = []
    for i, hz in enumerate([98.0, 712.0, 98.0, 712.0, 98.0, 712.0]):
        statuses.append(acc.update(_pt(i * 0.02, hz, vel_c_s=0.0)))
    assert any(s.action == "feedback_suppressed" for s in statuses)
    assert statuses[-1].lead_note_hz == 0.0

    # A single steady very high note folds safely into the natural harmonium register (<= 460 Hz)
    acc.reset()
    st_hi = acc.update(_pt(0.0, 712.0, vel_c_s=0.0))
    assert 300.0 <= st_hi.lead_note_hz <= 460.0


def test_real_keys_mode_uses_unmodified_discrete_real_samples() -> None:
    """Mode C (`real_keys`) must emit separate unmodified key hits inside E1..E4 with zero wobble."""
    calls: list[tuple[str, int | None, float | None]] = []

    class _SpyEngine:
        def note_on(self, midi_note: int, velocity: float = 0.8, freq_hz_override=None) -> None:
            calls.append(("on", midi_note, freq_hz_override))

        def note_off(self, midi_note: int) -> None:
            calls.append(("off", midi_note, None))

        def set_continuous_pitch(self, freq_hz: float, gate: bool, velocity: float = 0.8) -> None:
            if gate:
                calls.append(("cont_on", None, freq_hz))

        def set_bellows(self, pressure: float) -> None:
            pass

    spy = _SpyEngine()
    acc = LiveAccompanist(spy, mode="real_keys", raga="yaman", enable_drone=False, onset_confirm_frames=1)

    # Sing C3 steadily with mild vibrato (±15c) -> presses C3 (MIDI 48) ONCE, override=None, no chatter!
    for i in range(10):
        hz = 130.81 * (2.0 ** ((15.0 * math.sin(i)) / 1200.0))
        st = acc.update(_pt(i * 0.03, hz))
        assert st.action == "real_key_pressed"

    # Inject a 1-frame glitch (should be ignored completely — zero fluctuation!)
    acc.update(_pt(0.32, 246.94))

    # Sing G3 (196.0 Hz, MIDI 55) steadily -> clean note_off(48), note_on(55, override=None)
    for i in range(14):
        acc.update(_pt(0.35 + i * 0.02, 196.0))
    # Sing high A4 (440 Hz, above E4=64) steadily -> octave-folds into A3 (MIDI 57)
    for i in range(14):
        acc.update(_pt(0.75 + i * 0.02, 440.0))

    assert not any(c[0] == "cont_on" for c in calls), "real_keys must never wobble via continuous pitch!"
    note_ons = [(m, ov) for kind, m, ov in calls if kind == "on"]
    assert note_ons == [(48, None), (55, None), (57, None)]


def test_real_keys_stops_pa_ma_pa_ma_oscillation_but_follows_real_variation() -> None:
    """Holding right on the Pa/F# crack with ±50c wobble must stay locked (no pa-ma-pa-ma)."""
    calls: list[int] = []

    class _Spy:
        def note_on(self, midi_note: int, velocity: float = 0.8, freq_hz_override=None) -> None:
            calls.append(midi_note)

        def note_off(self, midi_note: int) -> None:
            pass

        def set_continuous_pitch(self, freq_hz: float, gate: bool, velocity: float = 0.8) -> None:
            pass

        def set_bellows(self, pressure: float) -> None:
            pass

    acc = LiveAccompanist(_Spy(), mode="real_keys", raga="yaman", enable_drone=False, onset_confirm_frames=2)
    # 1. Establish Pa (G3 = 196.0 Hz, MIDI 55)
    for i in range(12):
        acc.update(_pt(i * 0.015, 196.0))
    assert calls == [55]

    # 2. Singer stops/holds with ±48c wobble sitting right between G3 (196 Hz) and F#3 (185 Hz)
    for i in range(80):
        hz = 196.0 * (2.0 ** ((-35.0 + 48.0 * math.sin(i * 0.7)) / 1200.0))
        acc.update(_pt(0.20 + i * 0.015, hz))
    # Must NEVER ping-pong Pa->ma->Pa->ma!
    assert calls == [55], f"Expected rock-steady Pa [55], got ping-pong {calls}"

    # 3. Now singer DELIBERATELY moves down to Ma (F3 = 174.61 Hz, MIDI 53) and holds it
    for i in range(20):
        acc.update(_pt(1.50 + i * 0.015, 174.61))
    assert calls == [55, 53], f"Expected deliberate Pa->ma [55, 53], got {calls}"


def test_real_keys_holds_last_note_until_next_note_and_tracks_aroh_avaroh() -> None:
    """Stopping on Pa must hold Pa across silence until the singer sings the next note."""
    events: list[tuple[str, int]] = []

    class _Spy:
        def note_on(self, midi_note: int, velocity: float = 0.8, freq_hz_override=None) -> None:
            events.append(("on", midi_note))

        def note_off(self, midi_note: int) -> None:
            events.append(("off", midi_note))

        def set_continuous_pitch(self, freq_hz: float, gate: bool, velocity: float = 0.8) -> None:
            pass

        def set_bellows(self, pressure: float) -> None:
            pass

    acc = LiveAccompanist(_Spy(), mode="real_keys", raga="yaman", enable_drone=False, onset_confirm_frames=2)
    t = 0.0
    # Aroha: C3(48) D3(50) E3(52) F#3(54) G3(55=Pa) — each held ~240ms
    aroh_hz = [130.81, 146.83, 164.81, 185.00, 196.00]
    for hz in aroh_hz:
        for _ in range(16):
            acc.update(_pt(t, hz))
            t += 0.015

    assert [m for k, m in events if k == "on"] == [48, 50, 52, 54, 55]

    # Singer STOPS on Pa (G3=55) for 5 full seconds of silence!
    for _ in range(100):
        st = acc.update(_pt(t, 0.0, voiced=False))
        assert st.action == "holding_last_note"
        t += 0.05

    # Pa MUST still be held — zero note_off(55) during the entire 5s silence!
    assert ("off", 55) not in events

    # Singer sings the next note (A3=57, Dha) -> cleanly releases Pa(55) and presses Dha(57)!
    for _ in range(12):
        acc.update(_pt(t, 220.0))
        t += 0.015
    assert ("off", 55) in events
    assert [m for k, m in events if k == "on"][-1] == 57


def test_pure_real_keys_never_hijacked_during_pause_and_output_cb_safe() -> None:
    """In real_keys mode without a mukhda, pauses stay calm (no sudden improv/tihai blast)."""
    from harmonium.output import HarmoniumAudioOutput

    cfg = load_config()
    cfg.harmonium.enabled = True
    cfg.harmonium.accompaniment_mode = "real_keys"
    cfg.harmonium.enable_drone = False
    cfg.music.tonic_hz = 196.04
    sr = cfg.audio.sample_rate
    eng = HarmoniumEngine(sample_rate=sr, volume=0.55)
    sess = AccompanistSession(cfg, engine=eng, enable_harmonium_control=True)

    t = np.arange(int(1.0 * sr)) / sr
    tone = (0.3 * np.sin(2.0 * np.pi * 196.04 * t)).astype(np.float32)
    sil = np.zeros(int(2.5 * sr), dtype=np.float32)
    wav = np.concatenate([tone, sil])
    for s in range(0, wav.size, 256):
        sess.process_singer_chunk(wav[s : s + 256], capture_timestamp=(s + 256) / sr, tabla_enabled=False)
        sn = sess.snapshot((s + 256) / sr)
        if sn.harmonium_owner != "off":
            assert sn.harmonium_owner == "real_keys", f"Unexpected hijack to {sn.harmonium_owner}"

    # Verify PortAudio output callback catches unexpected errors cleanly (never crashes!)
    class _BrokenEngine:
        sample_rate = 44100

        def render(self, n: int):
            raise RuntimeError("boom")

    out = HarmoniumAudioOutput(_BrokenEngine())  # type: ignore[arg-type]
    buf = np.ones((256, 2), dtype=np.float32)
    out._callback(buf, 256, None, 0)
    assert np.all(buf == 0.0)
    assert out.diagnostics().status_other == 1
