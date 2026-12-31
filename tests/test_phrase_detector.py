"""Unit and end-to-end WAV replay tests for Phase 5 phrase detection & pause recognition."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from accompaniment.phrase_detector import VocalPhraseDetector
from audio.replay import analyze_vocal_file
from config.settings import load_config
from pitch.trajectory import TrajectoryPoint


def _pt(
    t: float,
    voiced: bool,
    swara: str = "S",
    cents: float = 0.0,
    vel_c_s: float = 0.0,
    sa_hz: float = 240.0,
) -> TrajectoryPoint:
    hz = sa_hz * (2.0 ** (cents / 1200.0)) if voiced else 0.0
    return TrajectoryPoint(
        timestamp_s=t,
        voiced=voiced,
        confidence=0.95 if voiced else 0.0,
        raw_f0_hz=hz,
        smoothed_f0_hz=hz,
        sa_hz=sa_hz,
        raw_cents_from_sa=cents if voiced else None,
        smoothed_cents_from_sa=cents if voiced else None,
        velocity_cents_per_s=vel_c_s if voiced else 0.0,
        swara=swara if voiced else None,
        display_symbol=swara if voiced else None,
        deviation_cents=0.0 if voiced else None,
    )


def _feed_segment(
    det: VocalPhraseDetector,
    t_start: float,
    dur: float,
    voiced: bool,
    hop: float = 0.01,
    swara: str = "S",
    cents: float = 0.0,
    vel_c_s: float = 0.0,
):
    completed = []
    state = det.current
    n = int(round(dur / hop))
    for i in range(n):
        state, ph = det.update(_pt(t_start + i * hop, voiced, swara, cents, vel_c_s))
        if ph is not None:
            completed.append(ph)
    return t_start + n * hop, state, completed


def test_short_breath_does_not_trigger_handoff() -> None:
    det = VocalPhraseDetector(hop_seconds=0.01)
    t = 0.0
    t, _, c1 = _feed_segment(det, t, 0.8, True, swara="S", cents=0.0)
    t, _, c2 = _feed_segment(det, t, 0.4, True, swara="G", cents=386.0)
    # 250 ms breath mid-phrase -> must stay breathing/holding, NO handoff!
    t, st_breath, c3 = _feed_segment(det, t, 0.25, False)
    assert st_breath.vocalist_state == "breathing"
    assert st_breath.harmonium_role == "holding"
    assert st_breath.pause_kind == "breath"
    assert c1 == [] and c2 == [] and c3 == []

    # Resuming continues the SAME phrase cleanly
    t, st_resume, _ = _feed_segment(det, t, 0.6, True, swara="P", cents=702.0)
    assert st_resume.vocalist_state == "singing"
    assert st_resume.harmonium_role == "following"
    assert st_resume.active_swara_sequence == ("S", "G", "P")


def test_resolved_nyasa_ending_hands_off_faster_than_unresolved() -> None:
    # Resolved ending on Sa (0c, low velocity) -> handoff after ~0.95s
    det_res = VocalPhraseDetector(hop_seconds=0.01)
    t = 0.0
    t, _, _ = _feed_segment(det_res, t, 0.7, True, swara="R", cents=204.0, vel_c_s=20.0)
    t, _, _ = _feed_segment(det_res, t, 0.9, True, swara="S", cents=0.0, vel_c_s=10.0)
    t, st_res, done_res = _feed_segment(det_res, t, 1.0, False)
    assert st_res.harmonium_role == "handoff_ready"
    assert len(done_res) == 1
    assert done_res[0].ended_on_nyasa is True
    assert done_res[0].end_swara == "S"
    assert done_res[0].handoff_confidence >= 0.70

    # Unresolved fast cut on Ni (1088c, 800 c/s) -> must NOT handoff after the same 1.0s!
    det_un = VocalPhraseDetector(hop_seconds=0.01)
    t = 0.0
    t, _, _ = _feed_segment(det_un, t, 0.7, True, swara="P", cents=702.0, vel_c_s=20.0)
    t, _, _ = _feed_segment(det_un, t, 0.9, True, swara="N", cents=1088.0, vel_c_s=800.0)
    t, st_un, done_un = _feed_segment(det_un, t, 1.0, False)
    assert st_un.harmonium_role != "handoff_ready"
    assert done_un == []

    # After longer silence (> 1.65s), it eventually hands off cleanly
    t, st_un2, done_un2 = _feed_segment(det_un, t, 0.9, False)
    assert st_un2.harmonium_role == "handoff_ready"
    assert len(done_un2) == 1
    assert done_un2[0].ended_on_nyasa is False


def test_stray_noise_blip_does_not_cancel_handoff() -> None:
    det = VocalPhraseDetector(hop_seconds=0.01, resume_confirm_s=0.04)
    t = 0.0
    t, _, _ = _feed_segment(det, t, 1.2, True, swara="S", cents=0.0)
    t, st, _ = _feed_segment(det, t, 1.1, False)
    assert st.harmonium_role == "handoff_ready"

    # Single 10 ms stray glitch -> stays in handoff_ready!
    t, st_blip, _ = _feed_segment(det, t, 0.01, True, swara="G", cents=386.0)
    assert st_blip.harmonium_role == "handoff_ready"

    # Sustained 120 ms real singing -> smoothly resumes following!
    t, st_back, _ = _feed_segment(det, t, 0.12, True, swara="R", cents=204.0)
    assert st_back.vocalist_state == "singing"
    assert st_back.harmonium_role == "following"


def test_multi_phrase_wav_distinguishes_breath_and_handoff(tmp_path: Path) -> None:
    sr = 44100
    sa = 240.0

    def _tone(cents: float, dur: float) -> np.ndarray:
        n = int(round(dur * sr))
        t = np.arange(n, dtype=np.float64) / float(sr)
        hz = sa * (2.0 ** (cents / 1200.0))
        sig = 0.4 * np.sin(2 * np.pi * hz * t) + 0.2 * np.sin(4 * np.pi * hz * t)
        fade = min(int(0.02 * sr), n // 10)
        if fade > 0:
            sig[:fade] *= np.linspace(0.0, 1.0, fade)
            sig[-fade:] *= np.linspace(1.0, 0.0, fade)
        return sig.astype(np.float32)

    sil = lambda d: np.zeros(int(round(d * sr)), dtype=np.float32)

    # Phrase 1 (with 200 ms breath mid-phrase!) -> 1.25 s handoff pause -> Phrase 2 -> 1.25 s pause
    audio = np.concatenate([
        _tone(0.0, 0.45),      # Sa
        _tone(203.91, 0.40),   # Re
        _tone(386.31, 0.40),   # Ga
        sil(0.20),             # Breath (must NOT split phrase!)
        _tone(701.96, 0.45),   # Pa
        _tone(0.0, 0.55),      # Sa (nyasa resolution)
        sil(1.25),             # Intentional handoff pause #1
        _tone(701.96, 0.45),   # Pa
        _tone(884.36, 0.35),   # Dha
        _tone(701.96, 0.50),   # Pa (nyasa resolution)
        sil(1.25),             # Intentional handoff pause #2
    ])
    wav_path = tmp_path / "two_phrases.wav"
    sf.write(str(wav_path), audio, sr)

    res = analyze_vocal_file(wav_path, load_config(), manual_tonic_hz=sa)
    assert len(res.phrases) == 2
    p1, p2 = res.phrases
    assert p1.pause_kind_after == "handoff"
    assert p1.ended_on_nyasa is True
    assert p1.end_swara == "S"
    assert "R" in p1.swara_sequence and "P" in p1.swara_sequence
    assert p2.pause_kind_after == "handoff"
    assert p2.end_swara == "P"


def test_performance_state_controller_full_turn_lifecycle() -> None:
    from accompaniment.state_controller import PerformanceStateController

    ctrl = PerformanceStateController(
        phrase_detector=VocalPhraseDetector(hop_seconds=0.01),
        default_accompaniment_window_s=2.8,
        reentry_warning_s=0.6,
    )
    states_seen: list[str] = []

    def _step(t_start: float, dur: float, voiced: bool, swara: str = "S", cents: float = 0.0) -> float:
        n = int(round(dur / 0.01))
        for i in range(n):
            snap, tr = ctrl.update(_pt(t_start + i * 0.01, voiced, swara, cents))
            if tr is not None:
                states_seen.append(tr.to_state)
        return t_start + n * 0.01

    t = 0.0
    t = _step(t, 1.0, True, "S", 0.0)         # SINGER_ACTIVE
    t = _step(t, 0.25, False)                 # BREATH_PAUSE (no AI_ACCOMPANYING)
    assert "AI_ACCOMPANYING" not in states_seen
    t = _step(t, 0.8, True, "P", 702.0)       # back to SINGER_ACTIVE
    t = _step(t, 1.2, False)                  # PHRASE_END -> AI_ACCOMPANYING
    assert "PHRASE_END" in states_seen
    assert "AI_ACCOMPANYING" in states_seen
    t = _step(t, 2.3, False)                  # approaching expected re-entry -> SINGER_REENTRY
    assert "SINGER_REENTRY" in states_seen
    t = _step(t, 0.2, True, "S", 0.0)         # confirmed vocalist return -> SINGER_ACTIVE
    assert states_seen[-1] == "SINGER_ACTIVE"


def test_performance_state_controller_on_real_csv_if_present() -> None:
    import csv
    import pytest
    from accompaniment.state_controller import PerformanceStateController
    from pitch.trajectory import PitchTrajectoryBuffer

    csv_path = Path(__file__).resolve().parents[1] / "recordings" / "phase2_test.csv"
    if not csv_path.exists():
        pytest.skip("Local recordings/phase2_test.csv not present")

    hop_s = 256 / 44100.0
    buf = PitchTrajectoryBuffer(history_seconds=60.0, hop_seconds=hop_s)
    ctrl = PerformanceStateController(phrase_detector=VocalPhraseDetector(hop_seconds=hop_s))
    seen: set[str] = set()
    with csv_path.open(encoding="utf-8") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            voiced = row["voiced"] == "1"
            f0 = float(row["f0_hz"]) if row["f0_hz"] else 0.0
            conf = float(row["confidence"]) if row["confidence"] else 0.0
            pt = buf.push(f0, conf, voiced, sa_hz=240.0, timestamp_s=i * hop_s)
            snap, _ = ctrl.update(pt)
            seen.add(snap.state)

    assert "SINGER_ACTIVE" in seen
    assert len(ctrl.transitions) >= 1
