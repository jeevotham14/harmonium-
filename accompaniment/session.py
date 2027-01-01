"""Phase 10 unified 10-phase session orchestrator (`AccompanistSession`).

Single authoritative runtime connecting:
1. Vocal pitch pipeline (FFT-YIN)
2. Tonic (Sa) detection & continuous swara mapping
3. Continuous pitch trajectory (One-Euro + median despike)
4. Ornament recognition (meend, kan, gamak, andolan, vibrato)
5. Digital harmonium engine (real multi-samples or calibrated synth) + follower
6. Vocal phrase / pause detection & performance-state controller
7. Raga-aware improvisation
8. Tabla stroke detection & adaptive Teentaal tracker
9. Mathematical Sam-synchronized tihai generator & scheduler
10. Mukhda recognition, re-entry prediction, and conflict-free AI/singer turn-taking

Shared cleanly by CLI (`main.py`), Streamlit dashboard (`dashboard/app.py`), and
end-to-end automated integration tests (`tests/test_integration.py`).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from accompaniment.phrase_detector import VocalPhraseDetector
from accompaniment.state_controller import PerformanceSnapshot, PerformanceStateController
from audio.level_meter import LevelMeter, LevelMetrics
from config.settings import AppConfig
from harmonium.follower import HarmoniumFollower
from harmonium.synth import HarmoniumEngine, HarmoniumState
from .live_accompanist import AccompanimentMode, LiveAccompanimentStatus, LiveAccompanist
from mukhda.coordinator import CoordinatorEvent, CoordinatorSnapshot, PerformanceCoordinator
from mukhda.profile import MukhdaProfile, load_mukhda
from music.ornaments import OrnamentEvent, OrnamentRecognizer
from music.swara import SwaraMapper, SwaraReading, parse_tonic_spec
from music.tonic_detector import TonicDetector, TonicEstimate
from pitch.base import PitchEstimate
from pitch.pipeline import LatencyStats, VocalPitchPipeline
from pitch.trajectory import PitchTrajectoryBuffer, TrajectoryPoint
from raga.raga_definition import get_raga
from rhythm.stroke_detector import TablaStroke, TablaStrokeDetector
from rhythm.taal_tracker import TaalState, TaalTracker
from rhythm.tabla_monitor import TablaInputMonitor, TablaMonitorSnapshot


@dataclass(frozen=True)
class SessionSnapshot:
    elapsed_s: float
    pitch: Optional[PitchEstimate]
    tonic: TonicEstimate
    swara: Optional[SwaraReading]
    latest_point: Optional[TrajectoryPoint]
    singer_level: Optional[LevelMetrics]
    tabla_monitor: Optional[TablaMonitorSnapshot]
    taal: TaalState
    perf: Optional[PerformanceSnapshot]
    mukhda: Optional[CoordinatorSnapshot]
    harmonium_owner: str          # 'live_sathi', 'melody_follow', 'coordinator', or 'off'
    harmonium_state: Optional[HarmoniumState]
    live_accompaniment: Optional[LiveAccompanimentStatus]
    ornament_count: int
    stroke_count: int
    latency: LatencyStats
    tick_compute_ms: float


def create_harmonium_engine(
    cfg: AppConfig,
    base_dir: Optional[Path] = None,
    allow_synth_fallback: bool = False,
):
    """Load the real acoustic `SampledHarmonium` bank (no silent oscillator fallback!).

    Raises `FileNotFoundError` if real WAV samples are missing unless
    `allow_synth_fallback=True` is explicitly requested.
    """
    root = base_dir or Path(__file__).resolve().parent.parent
    sample_dir = cfg.harmonium.sample_dir
    default_samples = root / "models" / "harmonium_samples"
    resolved_dir = Path(sample_dir) if sample_dir is not None else default_samples

    if resolved_dir.is_dir() and any(resolved_dir.glob("*.wav")):
        from harmonium.sampler import SampledHarmonium

        engine = SampledHarmonium(
            sample_dir=resolved_dir,
            sample_rate=cfg.audio.sample_rate,
            volume=cfg.harmonium.volume,
            register=cfg.harmonium.register,
        )
        return engine

    if not allow_synth_fallback:
        raise FileNotFoundError(
            f"Real harmonium WAV samples not found in '{resolved_dir}'. "
            "Refusing to silently fall back to an electronic oscillator. "
            "Restore models/harmonium_samples/*.wav or pass allow_synth_fallback=True."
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


class AccompanistSession:
    """Unified, thread-safe-control runtime orchestrating Phases 1-10 cleanly."""

    def __init__(
        self,
        cfg: AppConfig,
        engine=None,
        mukhda: Optional[MukhdaProfile] = None,
        enable_harmonium_control: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg
        self.sr = cfg.audio.sample_rate
        self.hop_s = cfg.pitch.hop_size / float(self.sr)

        # Phases 1-3: Vocal DSP & melody understanding
        self.pipeline = VocalPitchPipeline(self.sr, cfg.pitch)
        self.singer_meter = LevelMeter(self.sr, clip_threshold=cfg.tabla.clip_threshold)
        hop_rate = self.sr / float(cfg.pitch.hop_size)
        max_obs = max(cfg.music.min_voiced_frames * 2, int(round(cfg.music.history_seconds * hop_rate)))
        self.tonic_detector = TonicDetector(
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
        self.swara_mapper = SwaraMapper(tuning=cfg.music.tuning)  # type: ignore[arg-type]
        self.trajectory = PitchTrajectoryBuffer(
            history_seconds=cfg.trajectory.history_seconds,
            hop_seconds=self.hop_s,
            min_cutoff_hz=cfg.trajectory.min_cutoff_hz,
            beta=cfg.trajectory.beta,
            d_cutoff_hz=cfg.trajectory.d_cutoff_hz,
            enable_despike=cfg.trajectory.enable_despike,
            despike_threshold_cents=cfg.trajectory.despike_threshold_cents,
            swara_mapper=self.swara_mapper,
        )
        self.ornament_recognizer = OrnamentRecognizer(
            swara_mapper=self.swara_mapper,
            window_seconds=cfg.trajectory.ornament_window_s,
        )

        # Phase 4: Harmonium synthesis + follower
        self.harmonium_active = bool(
            cfg.harmonium.enabled if enable_harmonium_control is None else enable_harmonium_control
        )
        self.engine = engine if engine is not None else (
            create_harmonium_engine(cfg) if self.harmonium_active else None
        )
        self.follower: Optional[HarmoniumFollower] = (
            HarmoniumFollower(
                self.engine,
                mode=cfg.harmonium.mode,  # type: ignore[arg-type]
                hold_unvoiced_s=min(cfg.harmonium.hold_unvoiced_ms, 50.0) * 0.001,
                min_confidence=max(cfg.pitch.min_confidence, 0.72),
                onset_confirm_frames=4,
                self_echo_guard=True,
                tuning=cfg.music.tuning,
                tonic_hz=cfg.music.tonic_hz,
            )
            if self.engine is not None
            else None
        )
        # Simultaneous live accompanist (plays WHILE the singer is singing!)
        self.live_accompanist: Optional[LiveAccompanist] = (
            LiveAccompanist(
                self.engine,
                mode=cfg.harmonium.accompaniment_mode,  # type: ignore[arg-type]
                raga=cfg.raga.name,
                tuning=cfg.music.tuning,
                tonic_hz=cfg.music.tonic_hz,
                enable_drone=cfg.harmonium.enable_drone,
                min_confidence=max(cfg.pitch.min_confidence, 0.60),
                onset_confirm_frames=2,
            )
            if self.engine is not None
            else None
        )

        # Phase 5: Phrase / pause & turn-taking state controller
        self.phrase_detector = VocalPhraseDetector(
            breath_max_s=cfg.phrase.breath_max_s,
            phrase_end_min_s=cfg.phrase.phrase_end_min_s,
            handoff_resolved_s=cfg.phrase.handoff_resolved_s,
            handoff_unresolved_s=cfg.phrase.handoff_unresolved_s,
            min_phrase_duration_s=cfg.phrase.min_phrase_duration_s,
            resume_confirm_s=cfg.phrase.resume_confirm_s,
            nyasa_velocity_max_c_s=cfg.phrase.nyasa_velocity_max_c_s,
            hop_seconds=self.hop_s,
        )
        self.perf_controller = PerformanceStateController(phrase_detector=self.phrase_detector)

        # Phase 7: Tabla monitoring, stroke detection & adaptive Teentaal tracking
        self.tabla_monitor = TablaInputMonitor(self.sr, cfg.tabla)
        self.tabla_strokes = TablaStrokeDetector(
            sample_rate=self.sr,
            onset_multiplier=cfg.taal.onset_multiplier,
            bass_ratio_threshold=cfg.taal.bass_ratio_threshold,
        )
        self.taal_tracker = TaalTracker(
            taal=cfg.taal.name,
            min_bpm=cfg.taal.min_bpm,
            max_bpm=cfg.taal.max_bpm,
            initial_bpm=cfg.taal.initial_bpm,
        )

        # Phases 6, 8, 9: Unified Mukhda + Raga Improvisation + Tihai coordinator
        resolved_mukhda = mukhda
        if resolved_mukhda is None:
            if cfg.mukhda.profile_path:
                resolved_mukhda = load_mukhda(cfg.mukhda.profile_path)
            elif cfg.mukhda.notation:
                resolved_mukhda = MukhdaProfile.from_notation(
                    cfg.mukhda.notation,
                    raga_key=cfg.raga.name,
                    taal_key=cfg.taal.name,
                    tuning=cfg.music.tuning,
                    bpm=cfg.taal.initial_bpm or 110.0,
                    sa_hz=cfg.music.tonic_hz,
                )
        self.coordinator = PerformanceCoordinator(
            raga_key=cfg.raga.name,
            taal_key=cfg.taal.name,
            tuning=cfg.music.tuning,
            mukhda=resolved_mukhda,
            fallback_bpm=cfg.taal.initial_bpm or 110.0,
            seed=cfg.raga.seed,
            reentry_confirm_s=cfg.mukhda.reentry_confirm_s,
        )
        self.coordinator.recognizer.match_threshold = cfg.mukhda.match_threshold
        self.coordinator.recognizer.adapt_threshold = cfg.mukhda.adapt_threshold
        self.coordinator.recognizer.adapt_rate = cfg.mukhda.adapt_rate

        # Rolling session state
        self._frame_idx = 0
        self._latest_pitch: Optional[PitchEstimate] = None
        self._latest_singer_level: Optional[LevelMetrics] = None
        self._latest_tabla: Optional[TablaMonitorSnapshot] = None
        self._latest_tonic: TonicEstimate = self.tonic_detector.current
        self._latest_swara: Optional[SwaraReading] = None
        self._latest_point: Optional[TrajectoryPoint] = None
        self._latest_perf: Optional[PerformanceSnapshot] = None
        self._latest_mukhda: Optional[CoordinatorSnapshot] = None
        self._latest_live_status: Optional[LiveAccompanimentStatus] = None
        self._ornaments: deque[OrnamentEvent] = deque(maxlen=256)
        self._strokes: deque[TablaStroke] = deque(maxlen=512)
        self._coordinator_events: deque[CoordinatorEvent] = deque(maxlen=256)
        self._ornament_total: int = 0
        self._stroke_total: int = 0
        init_owner = (
            "off"
            if not self.harmonium_active
            else (
                "real_keys"
                if cfg.harmonium.accompaniment_mode == "real_keys"
                else ("melody_follow" if cfg.harmonium.accompaniment_mode == "melody_following" else "live_sathi")
            )
        )
        self._owner: str = init_owner
        self._last_tick_ms: float = 0.0

    @property
    def ornaments(self) -> list[OrnamentEvent]:
        return list(self._ornaments)

    @property
    def coordinator_events(self) -> list[CoordinatorEvent]:
        return list(self._coordinator_events)

    def set_raga(self, raga_key: str) -> None:
        raga = get_raga(raga_key)
        self.cfg.raga.name = raga.key
        self.coordinator.raga_key = raga.key
        if self.live_accompanist is not None:
            self.live_accompanist.set_raga(raga.key)
        from raga.improviser import RagaImproviser
        from tihai.generator import TihaiGenerator

        self.coordinator.improviser = RagaImproviser(
            raga=raga.key,
            tuning=self.cfg.music.tuning,
            seed=self.cfg.raga.seed,
        )
        self.coordinator.tihai_generator = TihaiGenerator(
            raga=raga.key,
            taal=self.cfg.taal.name,
            tuning=self.cfg.music.tuning,
        )

    def set_accompaniment_mode(self, mode: AccompanimentMode) -> None:
        self.cfg.harmonium.accompaniment_mode = mode
        if self.live_accompanist is not None:
            self.live_accompanist.set_mode(mode)

    def set_drone_enabled(self, enabled: bool) -> None:
        self.cfg.harmonium.enable_drone = bool(enabled)
        if self.live_accompanist is not None:
            self.live_accompanist.set_drone_enabled(enabled)

    def set_tonic_override(self, spec: Optional[str]) -> None:
        if spec is None or not str(spec).strip():
            self.cfg.music.tonic_hz = None
            self.tonic_detector.clear_manual_tonic()
            if self.follower is not None:
                self.follower.tonic_hz = None
            if self.live_accompanist is not None:
                self.live_accompanist.tonic_hz = None
        else:
            hz = parse_tonic_spec(str(spec))
            self.cfg.music.tonic_hz = hz
            self.tonic_detector.set_manual_tonic(hz)
            if self.follower is not None:
                self.follower.tonic_hz = hz
            if self.live_accompanist is not None:
                self.live_accompanist.tonic_hz = hz
        self._latest_tonic = self.tonic_detector.current

    def set_mukhda_notation(self, notation: Optional[str], bpm: float = 110.0) -> None:
        if notation is None or not notation.strip():
            self.coordinator.set_mukhda(None)
            self.cfg.mukhda.notation = None
            return
        prof = MukhdaProfile.from_notation(
            notation,
            raga_key=self.cfg.raga.name,
            taal_key=self.cfg.taal.name,
            tuning=self.cfg.music.tuning,
            bpm=bpm,
            sa_hz=self._latest_tonic.sa_hz,
        )
        self.cfg.mukhda.notation = notation.strip()
        self.coordinator.set_mukhda(prof)

    def reset(self) -> None:
        self.pipeline.reset()
        self.tonic_detector.reset()
        self.trajectory.reset()
        self.ornament_recognizer.reset()
        self.perf_controller.reset()
        self.tabla_strokes.reset()
        self.taal_tracker.reset()
        self.coordinator.reset()
        if self.follower is not None:
            self.follower.reset()
        if self.live_accompanist is not None:
            self.live_accompanist.reset()
        self._frame_idx = 0
        self._latest_pitch = None
        self._latest_swara = None
        self._latest_point = None
        self._latest_perf = None
        self._latest_mukhda = None
        self._latest_live_status = None
        self._ornaments.clear()
        self._strokes.clear()
        self._coordinator_events.clear()
        self._ornament_total = 0
        self._stroke_total = 0
        self._owner = "off" if not self.harmonium_active else "follower"

    def process_singer_chunk(
        self,
        samples: np.ndarray,
        capture_timestamp: float = 0.0,
        tabla_enabled: bool = True,
    ) -> list[tuple[PitchEstimate, TrajectoryPoint, list[OrnamentEvent]]]:
        """Process one singer audio chunk through Phases 1-6 & 9 with conflict-free harmonium control."""
        t0 = time.perf_counter()
        results: list[tuple[PitchEstimate, TrajectoryPoint, list[OrnamentEvent]]] = []
        if samples.size == 0:
            self._last_tick_ms = 0.0
            return results

        self._latest_singer_level = self.singer_meter.process(samples)
        estimates = self.pipeline.push_samples(samples, capture_timestamp=capture_timestamp)
        taal_snap = self.taal_tracker.current if tabla_enabled else None
        active_engine = self.engine if self.harmonium_active else None

        for est in estimates:
            self._latest_pitch = est
            self._latest_tonic = self.tonic_detector.update(est.f0_hz, est.confidence, est.voiced)
            sample_ts = (self._frame_idx * self.cfg.pitch.hop_size + self.cfg.pitch.frame_size * 0.5) / float(self.sr)
            self._frame_idx += 1

            pt = self.trajectory.push(
                f0_hz=est.f0_hz,
                confidence=est.confidence,
                voiced=est.voiced,
                sa_hz=self._latest_tonic.sa_hz,
                timestamp_s=sample_ts,
            )
            self._latest_point = pt
            new_orns = self.ornament_recognizer.update(self.trajectory.points, sample_ts)
            if new_orns:
                self._ornaments.extend(new_orns)
                self._ornament_total += len(new_orns)

            self._latest_perf, _ = self.perf_controller.update(pt, new_orns)

            # Single-owner harmonium arbitration:
            # First let coordinator evaluate re-entry / improvisation / tihai ownership.
            self._latest_mukhda, new_cevs = self.coordinator.update(
                sample_ts,
                pt,
                perf_snap=self._latest_perf,
                taal_state=taal_snap,
                sa_hz=self._latest_tonic.sa_hz,
                engine=active_engine,
            )
            if new_cevs:
                self._coordinator_events.extend(new_cevs)

            # In pure `real_keys` mode (with no mukhda loaded), NEVER let the pause
            # coordinator hijack the harmonium and blast random improv/tihai phrases!
            pure_real_keys = (
                self.live_accompanist is not None
                and self.live_accompanist.mode == "real_keys"
                and self.coordinator.mukhda is None
            )
            coord_owns = (not pure_real_keys) and (
                self._latest_mukhda.stage in ("AI_IMPROVISING", "AI_TIHAI", "SAM_LANDING")
            )
            if self.harmonium_active and self.live_accompanist is not None:
                if coord_owns:
                    # Pause simultaneous voices cleanly while coordinator plays pause improv/tihai
                    if self._owner != "coordinator":
                        self.live_accompanist.set_enabled(False)
                    self._owner = "coordinator"
                else:
                    if self._owner == "coordinator":
                        self.live_accompanist.set_enabled(True)
                    if self.live_accompanist.mode == "real_keys":
                        self._owner = "real_keys"
                    elif self.live_accompanist.mode == "melody_following":
                        self._owner = "melody_follow"
                    else:
                        self._owner = "live_sathi"
                    self._latest_live_status = self.live_accompanist.update(
                        pt,
                        sa_hz=self._latest_tonic.sa_hz,
                        taal_state=taal_snap,
                    )
            else:
                self._owner = "off"

            if est.voiced and self._latest_tonic.sa_hz is not None:
                self._latest_swara = self.swara_mapper.map_frequency(pt.smoothed_f0_hz, self._latest_tonic.sa_hz)
            else:
                self._latest_swara = None

            results.append((est, pt, new_orns))

        self._last_tick_ms = (time.perf_counter() - t0) * 1000.0
        return results

    def process_tabla_chunk(
        self,
        samples: np.ndarray,
        elapsed_s: float,
        base_timestamp_s: Optional[float] = None,
    ) -> list[TablaStroke]:
        """Process one tabla audio chunk through Phase 7 stroke & Teentaal tracking."""
        detected: list[TablaStroke] = []
        if samples.size > 0:
            self._latest_tabla = self.tabla_monitor.push_samples(samples)
            detected = self.tabla_strokes.push_samples(samples, base_timestamp_s=base_timestamp_s)
            for st in detected:
                self._strokes.append(st)
                self._stroke_total += 1
                self.taal_tracker.on_stroke(st)
        self.taal_tracker.advance(elapsed_s)
        return detected

    def snapshot(self, elapsed_s: float) -> SessionSnapshot:
        return SessionSnapshot(
            elapsed_s=elapsed_s,
            pitch=self._latest_pitch,
            tonic=self._latest_tonic,
            swara=self._latest_swara,
            latest_point=self._latest_point,
            singer_level=self._latest_singer_level,
            tabla_monitor=self._latest_tabla,
            taal=self.taal_tracker.current,
            perf=self._latest_perf,
            mukhda=self._latest_mukhda,
            harmonium_owner=self._owner,
            harmonium_state=self.engine.state() if self.engine is not None else None,
            live_accompaniment=self._latest_live_status,
            ornament_count=self._ornament_total,
            stroke_count=self._stroke_total,
            latency=self.pipeline.latency_stats(),
            tick_compute_ms=round(self._last_tick_ms, 3),
        )
