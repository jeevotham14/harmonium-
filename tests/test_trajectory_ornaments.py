"""Tests for Phase 3 continuous pitch trajectory, ornament recognition, WAV replay, and plots.

NOTE: Generated WAV fixtures in these tests are realistic *synthetic vocal-like* harmonic
signals (with breath noise, formant-like harmonic rolloff, and smooth amplitude envelopes)
used for deterministic unit testing — they are NOT recordings of a human vocalist.
If `recordings/phase2_test.csv` exists locally, an additional smoke test replays those real
captured frames through the trajectory and ornament pipeline.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio.replay import analyze_vocal_file
from config.settings import load_config
from dashboard.trajectory_plot import save_trajectory_plot
from music.ornaments import OrnamentRecognizer
from music.swara import SwaraMapper
from pitch.trajectory import OneEuroFilter, PitchTrajectoryBuffer


def _write_vocal_wav(
    path: Path,
    cents_curve_fn,
    duration_s: float,
    sa_hz: float = 240.0,
    sr: int = 44100,
    noise_std: float = 0.004,
) -> Path:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    cents = np.asarray(cents_curve_fn(t), dtype=np.float64)
    inst_hz = sa_hz * (2.0 ** (cents / 1200.0))
    phase = 2.0 * np.pi * np.cumsum(inst_hz) / float(sr)

    # Vocal-like harmonic rolloff + subtle breath noise + soft fade in/out
    sig = (
        0.42 * np.sin(phase)
        + 0.24 * np.sin(2.0 * phase + 0.2)
        + 0.14 * np.sin(3.0 * phase + 0.5)
        + 0.07 * np.sin(4.0 * phase + 0.9)
        + 0.03 * np.sin(5.0 * phase + 1.2)
    )
    rng = np.random.default_rng(17)
    sig += noise_std * rng.standard_normal(n)

    env = np.ones(n, dtype=np.float64)
    fade = min(int(0.025 * sr), n // 10)
    if fade > 0:
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
    sig = (sig * env).astype(np.float32)

    sf.write(str(path), sig, sr)
    return path


def test_one_euro_smooths_jitter_and_preserves_fast_glide() -> None:
    rng = np.random.default_rng(42)
    flt = OneEuroFilter(min_cutoff_hz=4.0, beta=0.015)
    hop = 256 / 44100.0

    # Stationary noisy pitch -> jitter variance must drop substantially
    raw_noise = rng.normal(0.0, 6.0, size=200)
    smooth_vals = [flt.filter(float(v), i * hop)[0] for i, v in enumerate(raw_noise)]
    assert np.std(smooth_vals[30:]) < np.std(raw_noise[30:]) * 0.65

    # Fast Sa -> Ga kan peak (400 cents) must be preserved (> 90% peak amplitude)
    flt.reset()
    t = np.arange(100) * hop
    curve = np.interp(t, [0.0, 0.15, 0.23, 0.31, 0.58], [0.0, 0.0, 386.0, 204.0, 204.0])
    out = [flt.filter(float(v), float(ts))[0] for v, ts in zip(curve, t)]
    assert max(out) > 350.0


def test_despike_suppresses_single_frame_octave_glitch_and_keeps_raw() -> None:
    buf = PitchTrajectoryBuffer(hop_seconds=256 / 44100.0, despike_threshold_cents=250.0)
    sa = 240.0
    pts = []
    for i in range(15):
        # Inject one isolated +1200c octave error at frame 7
        hz = sa * 2.0 if i == 7 else sa
        pts.append(buf.push(hz, confidence=0.95, voiced=True, sa_hz=sa, timestamp_s=i * buf.hop_seconds))

    # Raw pitch is strictly preserved
    assert math.isclose(pts[7].raw_f0_hz, sa * 2.0, rel_tol=1e-6)
    assert math.isclose(pts[7].raw_cents_from_sa or 0.0, 1200.0, abs_tol=0.1)
    # Smoothed pitch suppresses the isolated spike
    assert abs(pts[7].smoothed_cents_from_sa or 0.0) < 100.0

    # ASCII contour renders non-empty lines
    ascii_art = buf.render_ascii_trajectory(duration_s=1.0, width=40, height=5)
    assert "|" in ascii_art and "*" in ascii_art


def test_steady_sa_wav_produces_no_false_ornaments(tmp_path: Path) -> None:
    wav = _write_vocal_wav(tmp_path / "steady_sa.wav", lambda t: np.zeros_like(t), duration_s=1.2)
    cfg = load_config()
    res = analyze_vocal_file(wav, cfg, manual_tonic_hz=240.0)
    assert res.voiced_ratio > 0.90
    assert res.ornaments == []


def test_meend_wav_detected_with_passed_swaras(tmp_path: Path) -> None:
    # Smooth slow glide from Sa (0c) to Pa (702c) over 0.65 s
    wav = _write_vocal_wav(
        tmp_path / "meend_sa_pa.wav",
        lambda t: np.interp(t, [0.0, 0.20, 0.85, 1.25], [0.0, 0.0, 701.96, 701.96]),
        duration_s=1.25,
    )
    res = analyze_vocal_file(wav, load_config(), manual_tonic_hz=240.0)
    meends = [e for e in res.ornaments if e.kind == "meend"]
    assert len(meends) >= 1
    m = meends[0]
    assert m.from_swara == "S"
    assert m.to_swara == "P"
    assert any(s in m.passed_swaras for s in ("R", "g", "G", "m"))


def test_kan_swara_sa_ga_re_wav_detected(tmp_path: Path) -> None:
    # Classic Hindustani grace-note movement: Sa -> (Ga touch) -> Re
    wav = _write_vocal_wav(
        tmp_path / "kan_sa_ga_re.wav",
        lambda t: np.interp(
            t,
            [0.0, 0.25, 0.34, 0.43, 0.95],
            [0.0, 0.0, 386.31, 203.91, 203.91],
        ),
        duration_s=0.95,
    )
    res = analyze_vocal_file(wav, load_config(), manual_tonic_hz=240.0)
    kans = [e for e in res.ornaments if e.kind == "kan"]
    assert len(kans) >= 1, f"Expected kan event, got {res.ornaments}"
    k = kans[0]
    assert k.from_swara == "S"
    assert k.touched_swara == "G"
    assert k.to_swara == "R"


def test_gamak_wav_detected(tmp_path: Path) -> None:
    # Heavy rapid gamak around Ga (386c): 5.2 Hz, ±95c (= 190c peak-to-peak)
    wav = _write_vocal_wav(
        tmp_path / "gamak.wav",
        lambda t: 386.31 + 95.0 * np.sin(2.0 * np.pi * 5.2 * t),
        duration_s=1.4,
    )
    res = analyze_vocal_file(wav, load_config(), manual_tonic_hz=240.0)
    gamaks = [e for e in res.ornaments if e.kind == "gamak"]
    assert len(gamaks) >= 1, f"Expected gamak, got {res.ornaments}"
    assert gamaks[0].excursion_cents >= 100.0
    assert 3.5 <= (gamaks[0].rate_hz or 0.0) <= 8.5


def test_andolan_wav_detected(tmp_path: Path) -> None:
    # Slow, gentle Darbari-style andolan on komal Ga (316c): 1.8 Hz, ±38c (= 76c p2p)
    wav = _write_vocal_wav(
        tmp_path / "andolan.wav",
        lambda t: 315.64 + 38.0 * np.sin(2.0 * np.pi * 1.8 * t),
        duration_s=1.8,
    )
    res = analyze_vocal_file(wav, load_config(), manual_tonic_hz=240.0)
    andolans = [e for e in res.ornaments if e.kind == "andolan"]
    assert len(andolans) >= 1, f"Expected andolan, got {res.ornaments}"
    assert 0.8 <= (andolans[0].rate_hz or 0.0) <= 3.2


def test_vibrato_wav_detected(tmp_path: Path) -> None:
    # Vocal vibrato on Pa (702c): 5.6 Hz, ±22c (= 44c p2p)
    wav = _write_vocal_wav(
        tmp_path / "vibrato.wav",
        lambda t: 701.96 + 22.0 * np.sin(2.0 * np.pi * 5.6 * t),
        duration_s=1.4,
    )
    res = analyze_vocal_file(wav, load_config(), manual_tonic_hz=240.0)
    vibs = [e for e in res.ornaments if e.kind == "vibrato"]
    assert len(vibs) >= 1, f"Expected vibrato, got {res.ornaments}"
    assert 3.8 <= (vibs[0].rate_hz or 0.0) <= 8.5
    assert vibs[0].excursion_cents < 100.0


def test_trajectory_plot_export_creates_png(tmp_path: Path) -> None:
    wav = _write_vocal_wav(
        tmp_path / "plot_src.wav",
        lambda t: np.interp(t, [0.0, 0.2, 0.7, 1.1], [0.0, 0.0, 386.31, 203.91]),
        duration_s=1.1,
    )
    res = analyze_vocal_file(wav, load_config(), manual_tonic_hz=240.0)
    out_png = tmp_path / "traj.png"
    save_trajectory_plot(res.points, res.ornaments, out_png, sa_hz=240.0)
    assert out_png.exists() and out_png.stat().st_size > 10_000


def test_replay_existing_real_csv_if_present() -> None:
    csv_path = Path(__file__).resolve().parents[1] / "recordings" / "phase2_test.csv"
    if not csv_path.exists():
        pytest.skip("Local recordings/phase2_test.csv not present")

    buf = PitchTrajectoryBuffer(history_seconds=60.0, hop_seconds=256 / 44100.0)
    rec = OrnamentRecognizer(swara_mapper=SwaraMapper("just"), max_recent_events=128)
    voiced_count = 0
    with csv_path.open(encoding="utf-8") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            voiced = row["voiced"] == "1"
            f0 = float(row["f0_hz"]) if row["f0_hz"] else 0.0
            conf = float(row["confidence"]) if row["confidence"] else 0.0
            if voiced:
                voiced_count += 1
            pt = buf.push(f0, conf, voiced, sa_hz=240.0, timestamp_s=i * (256 / 44100.0))
            rec.update(buf.points, pt.timestamp_s)

    assert len(buf.points) > 0
    assert voiced_count > 0
