"""AI Hindustani Classical Harmonium Accompanist - Phases 1-4 Entry Point.

Phase 1: Dual mic capture, FFT-YIN F0 + confidence, tabla level monitor.
Phase 2: Automatic tonic (Sa) detection and continuous Hindustani swara mapping.
Phase 3: Edge-preserving pitch trajectory smoothing (One-Euro + median despike),
         real-time ornament recognition (meend, kan, gamak, andolan, vibrato),
         live ASCII contour, offline WAV replay (--singer-wav), and Matplotlib plot.
Phase 4: Digital harmonium synthesizer with registers, ADSR, continuous pitch control,
         MIDI-like note/pitch-bend API, low-latency output (--play-harmonium), and
         offline demo / vocal-following WAV rendering.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from accompaniment.phrase_detector import VocalPhraseDetector
from accompaniment.state_controller import PerformanceSnapshot, PerformanceStateController
from audio.capture import DualAudioCapture
from audio.devices import format_device_table, list_devices
from audio.level_meter import LevelMeter, LevelMetrics
from audio.replay import analyze_vocal_file
from config.settings import AppConfig, load_config
from dashboard.cli_monitor import build_rich_renderable, format_plain_line
from dashboard.trajectory_plot import save_trajectory_plot
from harmonium.follower import HarmoniumFollower
from harmonium.output import HarmoniumAudioOutput, render_demo_wav
from harmonium.registers import REGISTERS
from harmonium.synth import HarmoniumEngine
from mukhda.coordinator import CoordinatorSnapshot, PerformanceCoordinator
from mukhda.profile import (
    MukhdaProfile,
    analyze_mukhda_structure,
    learn_mukhda_from_wav,
    load_mukhda,
    save_mukhda,
)
from mukhda.renderer import render_full_flow_wav
from music.ornaments import OrnamentEvent, OrnamentRecognizer
from music.swara import SwaraMapper, SwaraReading, parse_tonic_spec
from music.tonic_detector import TonicDetector, TonicEstimate
from pitch.base import PitchEstimate
from pitch.pipeline import VocalPitchPipeline
from pitch.trajectory import PitchTrajectoryBuffer
from pitch.yin_detector import YinPitchDetector
from raga.improviser import ImprovisedPhrase, RagaImproviser
from raga.player import render_raga_demo_wav
from raga.raga_definition import RAGAS
from rhythm.stroke_detector import TablaStrokeDetector
from rhythm.taal import TAALS
from rhythm.taal_tracker import TaalTracker
from rhythm.tabla_monitor import TablaInputMonitor, TablaMonitorSnapshot
from tihai.generator import TihaiGenerator
from tihai.renderer import render_tihai_demo_wav


def _parse_device_arg(value: Optional[str]):
    if value is None:
        return None
    stripped = value.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI Hindustani Classical Harmonium Accompanist (Phase 1)"
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List all available audio input/output devices and exit.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a synthetic CPU benchmark for YIN accuracy and latency, then exit.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default_config.yaml).",
    )
    parser.add_argument("--singer-device", type=str, default=None, help="Singer mic index or name.")
    parser.add_argument("--tabla-device", type=str, default=None, help="Tabla mic index or name.")
    parser.add_argument("--singer-channel", type=int, default=None, help="0-based singer channel.")
    parser.add_argument("--tabla-channel", type=int, default=None, help="0-based tabla channel.")
    parser.add_argument(
        "--singer-only",
        action="store_true",
        help="Run with singer microphone only (disables tabla capture).",
    )
    parser.add_argument("--sample-rate", type=int, default=None, help="Sample rate in Hz.")
    parser.add_argument("--block-size", type=int, default=None, help="Audio callback block size.")
    parser.add_argument("--fmin", type=float, default=None, help="Minimum detectable F0 in Hz.")
    parser.add_argument("--fmax", type=float, default=None, help="Maximum detectable F0 in Hz.")
    parser.add_argument("--yin-threshold", type=float, default=None, help="YIN CMND threshold.")
    parser.add_argument(
        "--silence-rms",
        type=float,
        default=None,
        help="Minimum linear RMS amplitude to classify a frame as voiced.",
    )
    parser.add_argument(
        "--tonic",
        type=str,
        default=None,
        help="Manual tonic (Sa) override in Hz (e.g. '240') or note (e.g. 'C#3', 'D4').",
    )
    parser.add_argument(
        "--tuning",
        type=str,
        choices=("just", "equal"),
        default=None,
        help="Swara tuning reference: 'just' (default) or 'equal' (12-TET).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Automatically stop after N seconds (useful for tests).",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Print plain newline log lines instead of live Rich UI.",
    )
    parser.add_argument(
        "--record-csv",
        type=str,
        default=None,
        help="Optional CSV path to log raw/smoothed F0, confidence, swara, cents, and tabla dBFS.",
    )
    parser.add_argument(
        "--singer-wav",
        type=str,
        default=None,
        help="Offline replay mode: analyze a recorded vocal file (.wav/.flac/.mp3/.m4a).",
    )
    parser.add_argument(
        "--plot-trajectory",
        type=str,
        default=None,
        help="Save an annotated Matplotlib continuous pitch trajectory PNG to this path.",
    )
    parser.add_argument(
        "--play-harmonium",
        action="store_true",
        help="Enable live low-latency digital harmonium audio output following the vocalist.",
    )
    parser.add_argument(
        "--harmonium-mode",
        type=str,
        choices=("hybrid", "continuous", "keyboard"),
        default=None,
        help="Harmonium playing mode: 'hybrid' (unquantized natural, default), 'continuous', or 'keyboard' (Just-Intonation keys).",
    )
    parser.add_argument(
        "--harmonium-samples",
        type=str,
        default=None,
        help="Optional directory of real multi-sampled harmonium WAV notes (C3.wav, C#3.wav, ...).",
    )
    parser.add_argument(
        "--harmonium-register",
        type=str,
        choices=tuple(sorted(REGISTERS.keys())),
        default=None,
        help="Harmonium reed register / coupler.",
    )
    parser.add_argument(
        "--harmonium-volume",
        type=float,
        default=None,
        help="Harmonium master volume [0.0 .. 1.0].",
    )
    parser.add_argument(
        "--harmonium-timbre",
        type=float,
        default=None,
        help="Harmonium reed brightness / timbre [0.0 .. 1.0].",
    )
    parser.add_argument(
        "--harmonium-output-device",
        type=str,
        default=None,
        help="Audio output device index or name substring for harmonium.",
    )
    parser.add_argument(
        "--render-harmonium-demo",
        type=str,
        default=None,
        help="Render a 7.6s Hindustani harmonium demo WAV (Sa, meend, kan, andolan, gamak) and exit.",
    )
    parser.add_argument(
        "--output-wav",
        type=str,
        default=None,
        help="With --singer-wav: render the harmonium following accompaniment to this WAV path.",
    )
    parser.add_argument(
        "--raga",
        type=str,
        choices=tuple(sorted(RAGAS.keys())),
        default=None,
        help="Selected raga for rule-validated improvisation (default: yaman).",
    )
    parser.add_argument(
        "--render-raga-demo",
        type=str,
        default=None,
        help="Generate 4 rule-validated raga-aware harmonium responses and render to WAV.",
    )
    parser.add_argument(
        "--taal",
        type=str,
        choices=tuple(sorted(TAALS.keys())),
        default=None,
        help="Taal for live tabla tracking (default: teentaal).",
    )
    parser.add_argument(
        "--tabla-wav",
        type=str,
        default=None,
        help="Offline replay mode: analyze a tabla recording (.wav/.flac/.mp3) for tempo, strokes, and Sam.",
    )
    parser.add_argument(
        "--render-tihai-demo",
        type=str,
        default=None,
        help="Generate a mathematically Sam-synchronized tihai and render it to WAV with taal clicks.",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        default=110.0,
        help="Tempo (BPM) used for --render-tihai-demo (live mode auto-detects BPM from tabla).",
    )
    parser.add_argument(
        "--start-matra",
        type=int,
        default=7,
        help="Starting matra (1..16) for --render-tihai-demo.",
    )
    parser.add_argument(
        "--mukhda",
        type=str,
        default=None,
        help="Manual mukhda swara notation (e.g. '.N R G R S').",
    )
    parser.add_argument(
        "--mukhda-file",
        type=str,
        default=None,
        help="Path to a saved MukhdaProfile JSON file.",
    )
    parser.add_argument(
        "--learn-mukhda-wav",
        type=str,
        default=None,
        help="Learn a mukhda profile from a vocal recording (.wav/.flac/.mp3), analyze it, and optionally save.",
    )
    parser.add_argument(
        "--save-mukhda",
        type=str,
        default=None,
        help="Save the learned or manual mukhda profile to this JSON path.",
    )
    parser.add_argument(
        "--render-full-flow-demo",
        type=str,
        default=None,
        help="Render the full Phase 9 flow WAV (Mukhda -> Pause -> Improv -> Tihai -> Sam -> Resumed Mukhda).",
    )
    return parser


def apply_overrides(cfg: AppConfig, args: argparse.Namespace) -> AppConfig:
    if args.singer_device is not None:
        cfg.audio.singer_device = _parse_device_arg(args.singer_device)
    if args.tabla_device is not None:
        cfg.audio.tabla_device = _parse_device_arg(args.tabla_device)
    if args.singer_channel is not None:
        cfg.audio.singer_channel = args.singer_channel
    if args.tabla_channel is not None:
        cfg.audio.tabla_channel = args.tabla_channel
    if args.sample_rate is not None:
        cfg.audio.sample_rate = args.sample_rate
    if args.block_size is not None:
        cfg.audio.block_size = args.block_size
    if args.fmin is not None:
        cfg.pitch.fmin_hz = args.fmin
    if args.fmax is not None:
        cfg.pitch.fmax_hz = args.fmax
    if args.yin_threshold is not None:
        cfg.pitch.yin_threshold = args.yin_threshold
    if args.silence_rms is not None:
        cfg.pitch.silence_rms_threshold = args.silence_rms
    if args.tonic is not None:
        cfg.music.tonic_hz = parse_tonic_spec(args.tonic)
    if args.tuning is not None:
        cfg.music.tuning = args.tuning
    if args.play_harmonium:
        cfg.harmonium.enabled = True
    if args.harmonium_mode is not None:
        cfg.harmonium.mode = args.harmonium_mode
    if args.harmonium_samples is not None:
        cfg.harmonium.sample_dir = args.harmonium_samples
    if args.harmonium_register is not None:
        cfg.harmonium.register = args.harmonium_register
    if args.harmonium_volume is not None:
        cfg.harmonium.volume = args.harmonium_volume
    if args.harmonium_timbre is not None:
        cfg.harmonium.timbre = args.harmonium_timbre
    if args.harmonium_output_device is not None:
        cfg.harmonium.output_device = _parse_device_arg(args.harmonium_output_device)
    if args.raga is not None:
        cfg.raga.name = args.raga
    if args.taal is not None:
        cfg.taal.name = args.taal
    if args.mukhda is not None:
        cfg.mukhda.notation = args.mukhda
    if args.mukhda_file is not None:
        cfg.mukhda.profile_path = args.mukhda_file
    cfg.validate()
    return cfg


def run_benchmark(cfg: AppConfig) -> int:
    """Measure real YIN DSP compute latency and synthetic harmonic pitch accuracy."""
    sr = cfg.audio.sample_rate
    detector = YinPitchDetector(sr, cfg.pitch)
    rng = np.random.default_rng(42)

    test_freqs = [82.41, 110.0, 146.83, 196.0, 261.63, 329.63, 440.0, 587.33, 880.0]
    t = np.arange(cfg.pitch.frame_size, dtype=np.float64) / float(sr)

    print(
        f"Phase 1 YIN Benchmark | sr={sr} Hz | frame={cfg.pitch.frame_size} "
        f"({cfg.pitch.frame_size / sr * 1000:.1f} ms) | hop={cfg.pitch.hop_size} "
        f"({cfg.pitch.hop_size / sr * 1000:.1f} ms)"
    )
    print("-" * 78)
    print(f"{'Target Hz':>10} {'Measured Hz':>12} {'Err (cents)':>12} {'Conf':>8} {'DSP (ms)':>10}")

    dsp_times: list[float] = []
    # Warm-up pass
    warm = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    for _ in range(10):
        detector.detect(warm)

    for freq in test_freqs:
        # Harmonic vocal-like tone (fundamental + 3 harmonics + slight noise)
        sig = (
            0.35 * np.sin(2.0 * np.pi * freq * t)
            + 0.20 * np.sin(2.0 * np.pi * 2.0 * freq * t + 0.3)
            + 0.12 * np.sin(2.0 * np.pi * 3.0 * freq * t + 0.7)
            + 0.05 * np.sin(2.0 * np.pi * 4.0 * freq * t + 1.1)
            + 0.005 * rng.standard_normal(t.size)
        ).astype(np.float32)

        est = None
        for _ in range(25):
            est = detector.detect(sig)
            dsp_times.append(est.dsp_time_ms)
        assert est is not None
        cents_err = 1200.0 * np.log2(est.f0_hz / freq) if est.voiced and est.f0_hz > 0 else float("nan")
        print(
            f"{freq:10.2f} {est.f0_hz:12.2f} {cents_err:+12.2f} "
            f"{est.confidence * 100:7.1f}% {est.dsp_time_ms:10.3f}"
        )

    arr = np.asarray(dsp_times, dtype=np.float64)
    hop_budget_ms = (cfg.pitch.hop_size / float(sr)) * 1000.0
    print("-" * 78)
    print(
        f"Measured DSP time ({arr.size} voiced frames): "
        f"p50={np.percentile(arr, 50):.3f} ms | "
        f"p95={np.percentile(arr, 95):.3f} ms | "
        f"max={np.max(arr):.3f} ms | "
        f"hop budget={hop_budget_ms:.2f} ms"
    )
    print(
        "Note: Hardware audio I/O latency and window group delay "
        f"({0.5 * cfg.pitch.frame_size / sr * 1000:.1f} ms) are additional to DSP time."
    )
    return 0


def _print_summary(
    elapsed_s: float,
    capture: DualAudioCapture,
    pipeline: VocalPitchPipeline,
    tabla_monitor: TablaInputMonitor,
    tonic_detector: TonicDetector,
) -> None:
    diag = capture.diagnostics()
    lat = pipeline.latency_stats()
    voiced_pct = (100.0 * lat.voiced_frames / lat.frames_processed) if lat.frames_processed else 0.0
    t_snap = tabla_monitor.latest
    tonic = tonic_detector.current

    print("\n--- Session Summary ---")
    print(f"Duration:        {elapsed_s:.2f} s")
    print(f"Capture mode:    {diag.mode} ({diag.sample_rate} Hz, block {diag.block_size})")
    if tonic.sa_hz is not None:
        print(
            f"Tonic (Sa):      {tonic.sa_hz:.2f} Hz (~{tonic.note_label} {tonic.note_cents_off:+.1f}c) | "
            f"source={tonic.source} | confidence={tonic.confidence * 100:.1f}% | "
            f"obs={tonic.voiced_samples}"
        )
    else:
        print(f"Tonic (Sa):      not yet locked (calibrating, {tonic.voiced_samples} voiced obs)")
    print(
        f"Singer stream:   [{diag.singer.device_index}] {diag.singer.device_name} "
        f"(ch {diag.singer.channel}) | cb={diag.singer.callback_count} | "
        f"PA_ovr={diag.singer.status_overflows} | buf_ovr={diag.singer.buffer_stats.overrun_count} | "
        f"PA_latency={diag.singer.reported_latency_ms:.1f} ms"
    )
    if diag.tabla.enabled:
        spikes = t_snap.spike_count if t_snap else 0
        print(
            f"Tabla stream:    [{diag.tabla.device_index}] {diag.tabla.device_name} "
            f"(ch {diag.tabla.channel}) | cb={diag.tabla.callback_count} | "
            f"PA_ovr={diag.tabla.status_overflows} | buf_ovr={diag.tabla.buffer_stats.overrun_count} | "
            f"PA_latency={diag.tabla.reported_latency_ms:.1f} ms | spikes={spikes}"
        )
    else:
        print("Tabla stream:    disabled (--singer-only)")
    print(
        f"Pitch frames:    {lat.frames_processed} total | {lat.voiced_frames} voiced ({voiced_pct:.1f}%)"
    )
    print(
        f"DSP latency:     avg={lat.dsp_mean_ms:.3f} ms | p95={lat.dsp_p95_ms:.3f} ms | "
        f"max={lat.dsp_max_ms:.3f} ms (hop budget={pipeline.hop_size / diag.sample_rate * 1000:.2f} ms)"
    )
    print(f"Window delay:    {lat.window_group_delay_ms:.1f} ms (window len {lat.window_length_ms:.1f} ms)")


def _create_tonic_detector(cfg: AppConfig) -> TonicDetector:
    hop_rate = cfg.audio.sample_rate / float(cfg.pitch.hop_size)
    max_obs = max(cfg.music.min_voiced_frames * 2, int(round(cfg.music.history_seconds * hop_rate)))
    return TonicDetector(
        min_tonic_hz=cfg.music.tonic_min_hz,
        max_tonic_hz=cfg.music.tonic_max_hz,
        max_observations=max_obs,
        min_voiced_frames=cfg.music.min_voiced_frames,
        update_interval_frames=cfg.music.update_interval_frames,
        min_input_confidence=cfg.music.min_input_confidence,
        sigma_cents=cfg.music.sigma_cents,
        pa_weight=cfg.music.pa_weight,
        ma_weight=cfg.music.ma_weight,
        stability_weighting=cfg.music.stability_weighting,
        manual_tonic_hz=cfg.music.tonic_hz,
    )


def _create_harmonium_engine(cfg: AppConfig):
    # Prefer real multi-sampled harmonium WAVs when configured or present locally
    sample_dir = cfg.harmonium.sample_dir
    default_samples = Path(__file__).with_name("models") / "harmonium_samples"
    if sample_dir is None and default_samples.is_dir() and any(default_samples.glob("*.wav")):
        sample_dir = str(default_samples)
    if sample_dir is not None:
        from harmonium.sampler import SampledHarmonium

        return SampledHarmonium(
            sample_dir=sample_dir,
            sample_rate=cfg.audio.sample_rate,
            volume=cfg.harmonium.volume,
        )
    h = cfg.harmonium
    return HarmoniumEngine(
        sample_rate=cfg.audio.sample_rate,
        register=h.register,
        volume=h.volume,
        timbre=h.timbre,
        attack_ms=h.attack_ms,
        decay_ms=h.decay_ms,
        sustain_level=h.sustain_level,
        release_ms=h.release_ms,
        pitch_glide_ms=h.pitch_glide_ms,
        breath_noise_level=h.breath_noise_level,
    )


def run_replay(cfg: AppConfig, args: argparse.Namespace) -> int:
    result = analyze_vocal_file(args.singer_wav, cfg)
    print(f"Analyzed file:   {result.audio_path}")
    print(f"Duration:        {result.duration_s:.2f} s @ {result.sample_rate} Hz")
    print(f"Voiced frames:   {result.voiced_ratio * 100:.1f}%")
    if result.tonic.sa_hz is not None:
        print(
            f"Tonic (Sa):      {result.tonic.sa_hz:.2f} Hz (~{result.tonic.note_label} "
            f"{result.tonic.note_cents_off:+.1f}c) | source={result.tonic.source} | "
            f"conf={result.tonic.confidence * 100:.1f}%"
        )
    else:
        print("Tonic (Sa):      not locked (insufficient voiced audio)")
    print(
        f"DSP latency:     avg={result.dsp_mean_ms:.3f} ms | p95={result.dsp_p95_ms:.3f} ms"
    )
    print(f"Ornaments ({len(result.ornaments)}):")
    for ev in result.ornaments:
        print(f"  [{ev.start_s:5.2f}s-{ev.end_s:5.2f}s] {ev.kind.upper():<7} {ev.description}")
    print(f"Phrases / Handoffs ({len(result.phrases)}):")
    for ph in result.phrases:
        nyasa = "nyasa" if ph.ended_on_nyasa else "unresolved"
        print(
            f"  #{ph.phrase_id} [{ph.start_s:5.2f}s-{ph.end_s:5.2f}s] "
            f"{' '.join(ph.swara_sequence)} | {nyasa} | pause={ph.pause_kind_after} "
            f"(conf={ph.handoff_confidence * 100:.0f}%)"
        )

    if args.record_csv:
        csv_path = Path(args.record_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "timestamp_s", "voiced", "raw_f0_hz", "smoothed_f0_hz", "confidence",
                    "raw_cents_from_sa", "smoothed_cents_from_sa", "velocity_cents_per_s",
                    "swara", "deviation_cents",
                ]
            )
            for p in result.points:
                w.writerow(
                    [
                        f"{p.timestamp_s:.4f}", int(p.voiced),
                        f"{p.raw_f0_hz:.3f}", f"{p.smoothed_f0_hz:.3f}", f"{p.confidence:.4f}",
                        f"{p.raw_cents_from_sa:.2f}" if p.raw_cents_from_sa is not None else "",
                        f"{p.smoothed_cents_from_sa:.2f}" if p.smoothed_cents_from_sa is not None else "",
                        f"{p.velocity_cents_per_s:.1f}",
                        p.display_symbol or "",
                        f"{p.deviation_cents:.2f}" if p.deviation_cents is not None else "",
                    ]
                )
        print(f"Saved CSV log to: {args.record_csv}")

    if args.plot_trajectory:
        out = save_trajectory_plot(
            result.points,
            result.ornaments,
            args.plot_trajectory,
            title=f"Pitch Trajectory: {result.audio_path.name}",
            tuning=cfg.music.tuning,
            sa_hz=result.tonic.sa_hz,
        )
        print(f"Saved trajectory plot to: {out}")

    if args.output_wav:
        import soundfile as sf

        engine = _create_harmonium_engine(cfg)
        follower = HarmoniumFollower(
            engine,
            mode=cfg.harmonium.mode,  # type: ignore[arg-type]
            hold_unvoiced_s=cfg.harmonium.hold_unvoiced_ms * 0.001,
            min_confidence=cfg.pitch.min_confidence,
            tuning=cfg.music.tuning,
            tonic_hz=result.tonic.sa_hz,
        )
        hop = cfg.pitch.hop_size
        chunks = []
        for pt in result.points:
            follower.update(pt)
            chunks.append(engine.render(hop))
        follower.set_enabled(False)
        for _ in range(int(0.25 * cfg.audio.sample_rate / hop)):
            chunks.append(engine.render(hop))
        out_wav = Path(args.output_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), np.concatenate(chunks), cfg.audio.sample_rate)
        print(f"Saved harmonium accompaniment WAV to: {out_wav}")
    return 0


def run_tabla_replay(cfg: AppConfig, args: argparse.Namespace) -> int:
    from audio.replay import load_mono_audio

    sr = cfg.audio.sample_rate
    samples, _ = load_mono_audio(args.tabla_wav, target_sr=sr)
    stroke_det = TablaStrokeDetector(
        sample_rate=sr,
        onset_multiplier=cfg.taal.onset_multiplier,
        bass_ratio_threshold=cfg.taal.bass_ratio_threshold,
    )
    tracker = TaalTracker(
        taal=cfg.taal.name,
        min_bpm=cfg.taal.min_bpm,
        max_bpm=cfg.taal.max_bpm,
        initial_bpm=cfg.taal.initial_bpm,
    )
    bs = cfg.audio.block_size
    strokes = []
    for start in range(0, samples.shape[0], bs):
        new_strokes = stroke_det.push_samples(samples[start : start + bs])
        for st in new_strokes:
            strokes.append(st)
            tracker.on_stroke(st)
    for st in stroke_det.flush():
        strokes.append(st)
        tracker.on_stroke(st)

    state = tracker.advance(samples.shape[0] / float(sr))
    print(f"Analyzed tabla file: {args.tabla_wav}")
    print(f"Duration:            {samples.shape[0] / float(sr):.2f} s @ {sr} Hz")
    print(f"Detected strokes:    {len(strokes)}")
    if state.estimated_bpm is not None:
        print(
            f"Taal / Tempo:        {state.taal_name} | {state.estimated_bpm:.1f} BPM "
            f"(conf={state.tempo_confidence * 100:.0f}%)"
        )
        print(
            f"End position:        Matra {state.current_matra}/{state.num_matras} "
            f"[{state.marker or 'beat'}] ({state.expected_bol}) | "
            f"Sam conf={state.sam_confidence * 100:.0f}% | cycles={state.cycle_count}"
        )
        print(f"Grid:                {tracker.format_matra_grid()}")
    else:
        print("Tempo:               not locked (insufficient tabla strokes)")
    return 0


def run_live(cfg: AppConfig, args: argparse.Namespace) -> int:
    capture = DualAudioCapture(cfg.audio, singer_only=args.singer_only)
    pipeline = VocalPitchPipeline(cfg.audio.sample_rate, cfg.pitch)
    singer_meter = LevelMeter(cfg.audio.sample_rate, clip_threshold=cfg.tabla.clip_threshold)
    tabla_monitor = TablaInputMonitor(cfg.audio.sample_rate, cfg.tabla)
    tabla_strokes = TablaStrokeDetector(
        sample_rate=cfg.audio.sample_rate,
        onset_multiplier=cfg.taal.onset_multiplier,
        bass_ratio_threshold=cfg.taal.bass_ratio_threshold,
    )
    taal_tracker = TaalTracker(
        taal=cfg.taal.name,
        min_bpm=cfg.taal.min_bpm,
        max_bpm=cfg.taal.max_bpm,
        initial_bpm=cfg.taal.initial_bpm,
    )
    tonic_detector = _create_tonic_detector(cfg)
    swara_mapper = SwaraMapper(tuning=cfg.music.tuning)  # type: ignore[arg-type]
    hop_s = cfg.pitch.hop_size / float(cfg.audio.sample_rate)
    trajectory = PitchTrajectoryBuffer(
        history_seconds=cfg.trajectory.history_seconds,
        hop_seconds=hop_s,
        min_cutoff_hz=cfg.trajectory.min_cutoff_hz,
        beta=cfg.trajectory.beta,
        d_cutoff_hz=cfg.trajectory.d_cutoff_hz,
        enable_despike=cfg.trajectory.enable_despike,
        despike_threshold_cents=cfg.trajectory.despike_threshold_cents,
        swara_mapper=swara_mapper,
    )
    recognizer = OrnamentRecognizer(
        swara_mapper=swara_mapper,
        window_seconds=cfg.trajectory.ornament_window_s,
    )
    phrase_detector = VocalPhraseDetector(
        breath_max_s=cfg.phrase.breath_max_s,
        phrase_end_min_s=cfg.phrase.phrase_end_min_s,
        handoff_resolved_s=cfg.phrase.handoff_resolved_s,
        handoff_unresolved_s=cfg.phrase.handoff_unresolved_s,
        min_phrase_duration_s=cfg.phrase.min_phrase_duration_s,
        resume_confirm_s=cfg.phrase.resume_confirm_s,
        nyasa_velocity_max_c_s=cfg.phrase.nyasa_velocity_max_c_s,
        hop_seconds=hop_s,
    )
    perf_controller = PerformanceStateController(phrase_detector=phrase_detector)
    initial_mukhda: Optional[MukhdaProfile] = _resolve_mukhda_profile(cfg)
    coordinator = PerformanceCoordinator(
        raga_key=cfg.raga.name,
        taal_key=cfg.taal.name,
        tuning=cfg.music.tuning,
        mukhda=initial_mukhda,
        fallback_bpm=cfg.taal.initial_bpm or 110.0,
        seed=cfg.raga.seed,
        reentry_confirm_s=cfg.mukhda.reentry_confirm_s,
    )
    coordinator.recognizer.match_threshold = cfg.mukhda.match_threshold
    coordinator.recognizer.adapt_threshold = cfg.mukhda.adapt_threshold
    coordinator.recognizer.adapt_rate = cfg.mukhda.adapt_rate
    latest_perf_snap: Optional[PerformanceSnapshot] = None
    latest_mukhda_snap: Optional[CoordinatorSnapshot] = None
    detected_ornaments: list[OrnamentEvent] = []
    frame_idx = 0

    harmonium_engine: Optional[HarmoniumEngine] = None
    harmonium_follower: Optional[HarmoniumFollower] = None
    harmonium_output: Optional[HarmoniumAudioOutput] = None
    if cfg.harmonium.enabled:
        harmonium_engine = _create_harmonium_engine(cfg)
        harmonium_follower = HarmoniumFollower(
            harmonium_engine,
            mode=cfg.harmonium.mode,  # type: ignore[arg-type]
            hold_unvoiced_s=min(cfg.harmonium.hold_unvoiced_ms, 50.0) * 0.001,
            min_confidence=max(cfg.pitch.min_confidence, 0.72),
            onset_confirm_frames=4,
            self_echo_guard=True,
            tuning=cfg.music.tuning,
            tonic_hz=cfg.music.tonic_hz,
        )
        harmonium_output = HarmoniumAudioOutput(
            harmonium_engine,
            device=cfg.harmonium.output_device,
            block_size=cfg.audio.block_size,
            latency_hint=cfg.audio.latency_hint,
        )

    csv_file = None
    csv_writer = None
    if args.record_csv:
        csv_path = Path(args.record_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "elapsed_s",
                "voiced",
                "f0_hz",
                "smoothed_f0_hz",
                "confidence",
                "aperiodicity",
                "sa_hz",
                "sa_source",
                "sa_confidence",
                "swara",
                "swara_name",
                "saptak",
                "cents_from_sa",
                "smoothed_cents_from_sa",
                "velocity_cents_per_s",
                "deviation_cents",
                "ornament",
                "singer_rms_dbfs",
                "singer_clipped",
                "tabla_rms_dbfs",
                "tabla_active",
                "tabla_spike",
                "dsp_time_ms",
            ]
        )

    use_rich = not args.plain
    rich_live_cls = None
    if use_rich:
        try:
            from rich.live import Live
        except Exception:
            use_rich = False
        else:
            rich_live_cls = Live

    try:
        capture.start()
        if harmonium_output is not None:
            harmonium_output.start()
    except Exception as exc:
        capture.stop()
        if harmonium_output is not None:
            harmonium_output.stop()
        if csv_file is not None:
            csv_file.close()
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Tip: Run `python main.py --list-devices` to inspect available audio devices.", file=sys.stderr)
        return 1

    start_time = time.perf_counter()
    refresh_interval = 1.0 / cfg.monitor.refresh_hz
    plain_interval = cfg.monitor.plain_log_interval_s
    last_display = 0.0

    latest_pitch: Optional[PitchEstimate] = None
    latest_singer_level: Optional[LevelMetrics] = None
    latest_tabla: Optional[TablaMonitorSnapshot] = None
    latest_tonic: TonicEstimate = tonic_detector.current
    latest_swara: Optional[SwaraReading] = None

    def _poll_once(elapsed_s: float) -> None:
        nonlocal latest_pitch, latest_singer_level, latest_tabla, latest_tonic, latest_swara, latest_perf_snap, latest_mukhda_snap, frame_idx

        singer_chunk, singer_ts, _ = capture.singer_buffer.read_all()
        if singer_chunk.size > 0:
            latest_singer_level = singer_meter.process(singer_chunk)
            estimates = pipeline.push_samples(singer_chunk, capture_timestamp=singer_ts)
            if estimates:
                t_lv = latest_tabla.level if latest_tabla is not None else None
                for est in estimates:
                    latest_pitch = est
                    latest_tonic = tonic_detector.update(est.f0_hz, est.confidence, est.voiced)
                    sample_ts = (frame_idx * cfg.pitch.hop_size + cfg.pitch.frame_size * 0.5) / float(cfg.audio.sample_rate)
                    frame_idx += 1
                    pt = trajectory.push(
                        f0_hz=est.f0_hz,
                        confidence=est.confidence,
                        voiced=est.voiced,
                        sa_hz=latest_tonic.sa_hz,
                        timestamp_s=sample_ts,
                    )
                    if harmonium_follower is not None:
                        harmonium_follower.update(pt)
                    new_orns = recognizer.update(trajectory.points, sample_ts)
                    if new_orns:
                        detected_ornaments.extend(new_orns)
                    latest_perf_snap, _ = perf_controller.update(pt, new_orns)
                    taal_snap = taal_tracker.current if not capture.singer_only else None
                    # Pass harmonium engine only when live playback is explicitly enabled;
                    # coordinator silences AI playback strictly when exiting improv/tihai.
                    active_engine = harmonium_engine if (harmonium_engine is not None and cfg.harmonium.enabled) else None
                    latest_mukhda_snap, _ = coordinator.update(
                        sample_ts,
                        pt,
                        perf_snap=latest_perf_snap,
                        taal_state=taal_snap,
                        sa_hz=latest_tonic.sa_hz,
                        engine=active_engine,
                    )
                    orn_label = new_orns[-1].kind if new_orns else ""
                    if est.voiced and latest_tonic.sa_hz is not None:
                        latest_swara = swara_mapper.map_frequency(pt.smoothed_f0_hz, latest_tonic.sa_hz)
                    else:
                        latest_swara = None
                    if csv_writer is not None:
                        csv_writer.writerow(
                            [
                                f"{elapsed_s:.4f}",
                                int(est.voiced),
                                f"{est.f0_hz:.3f}",
                                f"{pt.smoothed_f0_hz:.3f}",
                                f"{est.confidence:.4f}",
                                f"{est.aperiodicity:.4f}",
                                f"{latest_tonic.sa_hz:.3f}" if latest_tonic.sa_hz is not None else "",
                                latest_tonic.source,
                                f"{latest_tonic.confidence:.4f}",
                                latest_swara.display_symbol if latest_swara else "",
                                latest_swara.swara_name if latest_swara else "",
                                latest_swara.saptak if latest_swara else "",
                                f"{pt.raw_cents_from_sa:.2f}" if pt.raw_cents_from_sa is not None else "",
                                f"{pt.smoothed_cents_from_sa:.2f}" if pt.smoothed_cents_from_sa is not None else "",
                                f"{pt.velocity_cents_per_s:.1f}",
                                f"{latest_swara.deviation_cents:.2f}" if latest_swara else "",
                                orn_label,
                                f"{est.rms_dbfs:.2f}",
                                int(latest_singer_level.clipped),
                                f"{t_lv.rms_dbfs:.2f}" if t_lv else "",
                                int(t_lv.is_active) if t_lv else "",
                                int(t_lv.energy_spike) if t_lv else "",
                                f"{est.dsp_time_ms:.3f}",
                            ]
                        )

        if not capture.singer_only:
            tabla_chunk, _, _ = capture.tabla_buffer.read_all()
            if tabla_chunk.size > 0:
                latest_tabla = tabla_monitor.push_samples(tabla_chunk)
                for st in tabla_strokes.push_samples(tabla_chunk):
                    taal_tracker.on_stroke(st)
            taal_tracker.advance(elapsed_s)

    try:
        if use_rich and rich_live_cls is not None:
            with rich_live_cls(refresh_per_second=int(max(1, round(cfg.monitor.refresh_hz)))) as live:
                while True:
                    elapsed = time.perf_counter() - start_time
                    _poll_once(elapsed)
                    if elapsed - last_display >= refresh_interval:
                        live.update(
                            build_rich_renderable(
                                elapsed,
                                latest_pitch,
                                latest_singer_level,
                                latest_tabla,
                                capture.diagnostics(),
                                pipeline.latency_stats(),
                                tonic=latest_tonic,
                                swara=latest_swara,
                                trajectory=trajectory,
                                ornaments=detected_ornaments,
                                harmonium_state=harmonium_engine.state() if harmonium_engine else None,
                                output_diag=harmonium_output.diagnostics() if harmonium_output else None,
                                perf_state=latest_perf_snap,
                                taal_tracker=taal_tracker if not capture.singer_only else None,
                                tihai_state=coordinator.tihai_scheduler.state,
                                mukhda_state=latest_mukhda_snap,
                            )
                        )
                        last_display = elapsed
                    if args.duration is not None and elapsed >= args.duration:
                        break
                    time.sleep(0.004)
        else:
            print(
                f"Started capture in '{capture.mode}' mode ({cfg.audio.sample_rate} Hz). "
                "Press Ctrl+C to stop."
            )
            while True:
                elapsed = time.perf_counter() - start_time
                _poll_once(elapsed)
                if elapsed - last_display >= plain_interval:
                    print(
                        format_plain_line(
                            elapsed,
                            latest_pitch,
                            latest_singer_level,
                            latest_tabla,
                            capture.diagnostics(),
                            pipeline.latency_stats(),
                            tonic=latest_tonic,
                            swara=latest_swara,
                        ),
                        flush=True,
                    )
                    last_display = elapsed
                if args.duration is not None and elapsed >= args.duration:
                    break
                time.sleep(0.004)
    except KeyboardInterrupt:
        pass
    finally:
        total_elapsed = time.perf_counter() - start_time
        if harmonium_output is not None:
            out_diag = harmonium_output.diagnostics()
            harmonium_output.stop()
        else:
            out_diag = None
        capture.stop()
        if csv_file is not None:
            csv_file.close()
        _print_summary(total_elapsed, capture, pipeline, tabla_monitor, tonic_detector)
        print(f"Ornaments seen:  {len(detected_ornaments)}")
        if out_diag is not None:
            print(
                f"Harmonium out:   [{out_diag.device_index}] {out_diag.device_name} | "
                f"cb={out_diag.callback_count} | PA_underrun={out_diag.status_underflows} | "
                f"lat={out_diag.reported_latency_ms:.1f} ms | "
                f"render={out_diag.render_mean_ms:.2f}/{out_diag.render_p95_ms:.2f}/{out_diag.render_max_ms:.2f} ms"
            )
        if args.record_csv:
            print(f"Saved CSV log to: {args.record_csv}")
        if args.plot_trajectory:
            out = save_trajectory_plot(
                trajectory.points,
                detected_ornaments,
                args.plot_trajectory,
                title="Live Vocal Pitch Trajectory & Ornaments",
                tuning=cfg.music.tuning,
                sa_hz=latest_tonic.sa_hz,
            )
            print(f"Saved trajectory plot to: {out}")
    return 0


def _resolve_mukhda_profile(cfg: AppConfig, bpm: float = 110.0) -> Optional[MukhdaProfile]:
    if cfg.mukhda.profile_path:
        return load_mukhda(cfg.mukhda.profile_path)
    if cfg.mukhda.notation:
        return MukhdaProfile.from_notation(
            cfg.mukhda.notation,
            raga_key=cfg.raga.name,
            taal_key=cfg.taal.name,
            tuning=cfg.music.tuning,
            bpm=bpm,
            sa_hz=cfg.music.tonic_hz,
        )
    return None


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        try:
            devices = list_devices(input_only=False)
        except Exception as exc:
            print(f"ERROR listing devices: {exc}", file=sys.stderr)
            return 1
        print(format_device_table(devices))
        return 0

    try:
        cfg = apply_overrides(load_config(args.config), args)
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.benchmark:
        return run_benchmark(cfg)

    if args.render_harmonium_demo:
        default_samples = Path(__file__).with_name("models") / "harmonium_samples"
        sdir = cfg.harmonium.sample_dir
        if sdir is None and default_samples.is_dir() and any(default_samples.glob("*.wav")):
            sdir = str(default_samples)
        # Default to C#3 (138.67 Hz) when playing native real samples (E1..E4 range!)
        sa_hz = cfg.music.tonic_hz if cfg.music.tonic_hz is not None else (138.67 if sdir else 240.0)
        out = render_demo_wav(
            args.render_harmonium_demo,
            sa_hz=sa_hz,
            sample_rate=cfg.audio.sample_rate,
            register=cfg.harmonium.register,
            volume=cfg.harmonium.volume,
            timbre=cfg.harmonium.timbre,
            block_size=cfg.audio.block_size,
            sample_dir=sdir,
        )
        src_desc = f"REAL SAMPLES ({sdir})" if sdir else f"synth register={cfg.harmonium.register}"
        print(
            f"Rendered harmonium demo WAV: {out} "
            f"(Sa={sa_hz:.2f} Hz, source={src_desc}, volume={cfg.harmonium.volume:.2f})"
        )
        return 0

    if args.render_raga_demo:
        engine = _create_harmonium_engine(cfg)
        sa_hz = cfg.music.tonic_hz if cfg.music.tonic_hz is not None else 196.04
        imp = RagaImproviser(
            raga=cfg.raga.name,
            tuning=cfg.music.tuning,
            max_notes=cfg.raga.max_notes,
            min_notes=cfg.raga.min_notes,
            seed=cfg.raga.seed if cfg.raga.seed is not None else 42,
        )
        phrases: list[ImprovisedPhrase] = []
        print(f"Generating 4 rule-validated responses for {imp.raga.name} (Sa={sa_hz:.2f} Hz, {cfg.music.tuning}):")
        for i in range(4):
            ph = imp.generate_response(preceding_phrase=None, window_s=3.0, sa_hz=sa_hz)
            phrases.append(ph)
            print(
                f"  #{i + 1} [{ph.strategy:<20}] {' '.join(ph.symbols)} | "
                f"dur={ph.total_duration_s:.2f}s | valid={ph.validation.valid} "
                f"(score={ph.validation.adherence_score:.2f})"
            )
        out = render_raga_demo_wav(
            args.render_raga_demo,
            phrases,
            engine,
            sample_rate=cfg.audio.sample_rate,
            sa_hz=sa_hz,
        )
        print(f"Saved raga improvisation demo WAV to: {out}")
        return 0

    if args.render_tihai_demo:
        engine = _create_harmonium_engine(cfg)
        sa_hz = cfg.music.tonic_hz if cfg.music.tonic_hz is not None else 196.04
        gen = TihaiGenerator(raga=cfg.raga.name, taal=cfg.taal.name, tuning=cfg.music.tuning)
        plan = gen.generate(start_matra=args.start_matra, bpm=args.bpm, sa_hz=sa_hz)
        print(
            f"Generated {gen.raga.name} tihai in {gen.taal.name} "
            f"(Sa={sa_hz:.2f} Hz, {args.bpm:.1f} BPM, start matra={plan.start_matra}):"
        )
        print(f"  Pattern:    {plan.format_notation()}")
        print(
            f"  Timing:     span={plan.span_matras:g} beats ({plan.cycles_spanned} cycle(s)) | "
            f"palla={plan.palla_duration_matras:g} | dam={plan.dam_matras:g} | "
            f"subdiv={plan.subdivision}x | Sam at +{plan.total_duration_s:.3f}s"
        )
        print(
            f"  Validation: valid={plan.validation.valid} (score={plan.validation.adherence_score:.2f})"
        )
        out = render_tihai_demo_wav(
            args.render_tihai_demo,
            plan,
            engine,
            sample_rate=cfg.audio.sample_rate,
            with_taal_clicks=True,
        )
        print(f"Saved tihai demo WAV to: {out}")
        return 0

    if args.learn_mukhda_wav:
        profile = learn_mukhda_from_wav(
            args.learn_mukhda_wav,
            cfg,
            raga_key=cfg.raga.name,
            taal_key=cfg.taal.name,
            bpm=args.bpm,
        )
        struct = analyze_mukhda_structure(profile, taal_key=cfg.taal.name)
        print(f"Learned mukhda from: {args.learn_mukhda_wav}")
        print(f"  Swaras:      {' '.join(profile.swara_sequence)} (Sam={struct.sam_swara}, idx={struct.sam_index})")
        print(
            f"  Melodic:     range={struct.melodic_range_cents:.0f}c | "
            f"direction={struct.contour_direction} | dominant={struct.dominant_swara}"
        )
        print(
            f"  Rhythmic:    duration={struct.total_duration_s:.2f}s | "
            f"pickup={struct.pickup_matras:.2f} beats | "
            f"expected_start_matra={struct.expected_start_matra} | "
            f"density={struct.notes_per_second:.2f} notes/s"
        )
        if args.save_mukhda:
            saved = save_mukhda(profile, args.save_mukhda)
            print(f"  Saved JSON:  {saved}")
        return 0

    if args.render_full_flow_demo:
        profile = _resolve_mukhda_profile(cfg, bpm=args.bpm)
        if profile is None:
            default_notation = {
                "yaman": ".N R G R S",
                "bhairav": "G m r S",
                "bhupali": "P G R S",
            }.get(cfg.raga.name, ".N R G R S")
            profile = MukhdaProfile.from_notation(
                default_notation,
                raga_key=cfg.raga.name,
                taal_key=cfg.taal.name,
                tuning=cfg.music.tuning,
                bpm=args.bpm,
                sa_hz=cfg.music.tonic_hz if cfg.music.tonic_hz is not None else 196.04,
            )
        if args.save_mukhda:
            save_mukhda(profile, args.save_mukhda)
        engine = _create_harmonium_engine(cfg)
        sa_hz = cfg.music.tonic_hz if cfg.music.tonic_hz is not None else 196.04
        report = render_full_flow_wav(
            args.render_full_flow_demo,
            profile,
            engine,
            bpm=args.bpm,
            sa_hz=sa_hz,
            sample_rate=cfg.audio.sample_rate,
            tuning=cfg.music.tuning,
            with_taal_clicks=True,
            seed=cfg.raga.seed if cfg.raga.seed is not None else 42,
        )
        print(
            f"Rendered full Phase 9 flow WAV: {report.output_path} "
            f"({report.total_duration_s:.2f}s, {report.raga_key}/{report.taal_key}, "
            f"Sa={report.sa_hz:.2f} Hz, {report.bpm:.1f} BPM)"
        )
        print(f"  Mukhda:         {report.mukhda_notation}")
        print(f"  Improvisation:  {report.improv_notation}")
        print(f"  Tihai:          {report.tihai_notation}")
        print(
            f"  Sam landing:    {report.sam_time_s:.3f}s | "
            f"Resumed mukhda: {report.resumed_mukhda_time_s:.3f}s"
        )
        return 0

    if args.tabla_wav:
        return run_tabla_replay(cfg, args)

    if args.singer_wav:
        return run_replay(cfg, args)

    return run_live(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
