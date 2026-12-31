"""Offline audio file replay through the exact real-time Phase 1-3 vocal pipeline.

Lets you test pitch tracking, tonic detection, swara mapping, continuous trajectory
smoothing, and ornament recognition using any recorded vocal clip (.wav, .flac,
.mp3, .m4a) without needing a studio microphone setup.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from accompaniment.phrase_detector import VocalPhrase, VocalPhraseDetector
from config.settings import AppConfig
from music.ornaments import OrnamentEvent, OrnamentRecognizer
from music.swara import SwaraMapper
from music.tonic_detector import TonicDetector, TonicEstimate
from pitch.pipeline import VocalPitchPipeline
from pitch.trajectory import PitchTrajectoryBuffer, TrajectoryPoint


@dataclass(frozen=True)
class ReplayResult:
    audio_path: Path
    sample_rate: int
    duration_s: float
    tonic: TonicEstimate
    points: list[TrajectoryPoint]
    ornaments: list[OrnamentEvent]
    phrases: list[VocalPhrase]
    voiced_ratio: float
    dsp_mean_ms: float
    dsp_p95_ms: float


def load_mono_audio(path: str | Path, target_sr: int) -> tuple[np.ndarray, int]:
    """Load an audio file as mono float32 resampled to `target_sr`."""
    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    samples: Optional[np.ndarray] = None
    sr: int = target_sr

    # Prefer soundfile for lossless WAV/FLAC/OGG
    try:
        import soundfile as sf

        data, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        samples = np.mean(data, axis=1, dtype=np.float32)
        sr = int(file_sr)
    except Exception:
        # Fall back to librosa for MP3/M4A etc.
        import librosa

        data, file_sr = librosa.load(str(audio_path), sr=target_sr, mono=True)
        samples = np.asarray(data, dtype=np.float32)
        sr = int(file_sr)

    if sr != target_sr:
        try:
            from scipy.signal import resample_poly
            from math import gcd

            g = gcd(int(target_sr), int(sr))
            up = int(target_sr) // g
            down = int(sr) // g
            samples = resample_poly(samples, up, down).astype(np.float32)
        except Exception as exc:
            raise RuntimeError(f"Failed to resample {sr} Hz -> {target_sr} Hz: {exc}") from exc
        sr = target_sr

    return np.ascontiguousarray(samples, dtype=np.float32), sr


def analyze_vocal_file(
    audio_path: str | Path,
    cfg: AppConfig,
    manual_tonic_hz: Optional[float] = None,
) -> ReplayResult:
    """Replay a recorded vocal file chunk-by-chunk through Phases 1-3."""
    sr = cfg.audio.sample_rate
    samples, _ = load_mono_audio(audio_path, target_sr=sr)
    duration_s = samples.shape[0] / float(sr)

    hop_s = cfg.pitch.hop_size / float(sr)
    pipeline = VocalPitchPipeline(sr, cfg.pitch)
    swara_mapper = SwaraMapper(tuning=cfg.music.tuning)  # type: ignore[arg-type]

    hop_rate = sr / float(cfg.pitch.hop_size)
    max_obs = max(cfg.music.min_voiced_frames * 2, int(round(cfg.music.history_seconds * hop_rate)))
    tonic_det = TonicDetector(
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
        manual_tonic_hz=manual_tonic_hz if manual_tonic_hz is not None else cfg.music.tonic_hz,
    )

    trajectory = PitchTrajectoryBuffer(
        history_seconds=max(duration_s + 1.0, cfg.trajectory.history_seconds),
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
        max_recent_events=256,
    )
    phrase_det = VocalPhraseDetector(
        breath_max_s=cfg.phrase.breath_max_s,
        phrase_end_min_s=cfg.phrase.phrase_end_min_s,
        handoff_resolved_s=cfg.phrase.handoff_resolved_s,
        handoff_unresolved_s=cfg.phrase.handoff_unresolved_s,
        min_phrase_duration_s=cfg.phrase.min_phrase_duration_s,
        resume_confirm_s=cfg.phrase.resume_confirm_s,
        nyasa_velocity_max_c_s=cfg.phrase.nyasa_velocity_max_c_s,
        hop_seconds=hop_s,
        max_phrase_history=128,
    )

    all_points: list[TrajectoryPoint] = []
    all_ornaments: list[OrnamentEvent] = []
    all_phrases: list[VocalPhrase] = []
    frame_idx = 0
    bs = cfg.audio.block_size

    for start in range(0, samples.shape[0], bs):
        chunk = samples[start : start + bs]
        for est in pipeline.push_samples(chunk):
            ts = (frame_idx * cfg.pitch.hop_size + cfg.pitch.frame_size * 0.5) / float(sr)
            frame_idx += 1
            t_est = tonic_det.update(est.f0_hz, est.confidence, est.voiced)
            pt = trajectory.push(
                f0_hz=est.f0_hz,
                confidence=est.confidence,
                voiced=est.voiced,
                sa_hz=t_est.sa_hz,
                timestamp_s=ts,
            )
            all_points.append(pt)
            new_orns = recognizer.update(trajectory.points, ts)
            all_ornaments.extend(new_orns)
            _, done_phrase = phrase_det.update(pt, new_orns)
            if done_phrase is not None:
                all_phrases.append(done_phrase)

    lat = pipeline.latency_stats()
    voiced_ratio = (lat.voiced_frames / lat.frames_processed) if lat.frames_processed else 0.0
    return ReplayResult(
        audio_path=Path(audio_path),
        sample_rate=sr,
        duration_s=duration_s,
        tonic=tonic_det.current,
        points=all_points,
        ornaments=all_ornaments,
        phrases=all_phrases,
        voiced_ratio=voiced_ratio,
        dsp_mean_ms=lat.dsp_mean_ms,
        dsp_p95_ms=lat.dsp_p95_ms,
    )
