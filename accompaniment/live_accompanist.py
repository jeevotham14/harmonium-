"""Real-time simultaneous harmonium accompaniment engine (`LiveAccompanist`).

Generates live harmonium output **while the vocalist is actively singing** — never
waiting for silence or phrase completion, and never replaying prerecorded phrases.

Provides two explicit selectable performance modes:
1. `melody_following`:
   Low-latency continuous melodic following preserving *meend*, *kan*, *gamak*, and
   *andolan* with natural bellows dynamics (no 12-TET autotune snapping).
2. `intelligent_accompaniment`:
   Behaves like a human harmonium *sathi* sitting beside the vocalist:
   - Tracks melodic direction (`ascending`, `descending`, `steady`) and current swara.
   - Respects the selected raga (`aroha`, `avaroha`, `vadi`, `samvadi`, `allowed_swaras`).
   - Adds a gentle tonic (`Sa`) mandra drone pedal and tasteful consonant support notes
     (e.g., *Sa*, *Pa*, *vadi*, *samvadi*, or short echoing *chhaya* responses) instead
     of mechanically duplicating every raw vocal fluctuation.
   - Coordinates dynamics and articulation with live tabla/taal position (**Sam** accented,
     **Tali** warm, **Khali** lighter and open).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional

from music.swara import SwaraMapper
from pitch.trajectory import TrajectoryPoint
from raga.raga_definition import (
    RagaDefinition,
    build_transition_weights,
    get_raga,
    strip_saptak,
    symbol_to_cents,
    symbol_to_hz,
    symbol_to_key_id,
)
from rhythm.taal_tracker import TaalState

AccompanimentMode = Literal["melody_following", "intelligent_accompaniment", "real_keys"]


@dataclass(frozen=True)
class LiveAccompanimentStatus:
    mode: AccompanimentMode
    active: bool
    melodic_direction: str              # 'ascending', 'descending', 'steady', 'idle'
    current_swara: Optional[str]        # Singer's detected swara
    lead_note_hz: float                 # Sounding main harmonium voice Hz (0 if silent)
    support_swara: Optional[str]        # Soft supporting/consonant swara (Intelligent mode)
    drone_active: bool
    taal_accent: str                    # 'SAM', 'TALI', 'KHALI', or 'normal'
    action: str                         # e.g. 'continuous_follow', 'raga_shadow', 'sathi_support', 'hold_pedal'


class LiveAccompanist:
    """Simultaneous real-time harmonium player for live vocal singing."""

    def __init__(
        self,
        engine,
        mode: AccompanimentMode = "intelligent_accompaniment",
        raga: str | RagaDefinition = "yaman",
        tuning: str = "just",
        tonic_hz: Optional[float] = None,
        enable_drone: bool = True,
        min_confidence: float = 0.60,
        onset_confirm_frames: int = 2,
        hold_unvoiced_s: float = 0.09,
        self_echo_guard: bool = True,
        volume_scale: float = 0.90,
        support_delay_s: float = 0.055,
    ) -> None:
        if mode not in ("melody_following", "intelligent_accompaniment", "real_keys"):
            raise ValueError(
                f"Unsupported accompaniment mode {mode!r}; expected "
                "'melody_following', 'intelligent_accompaniment', or 'real_keys'."
            )
        self.engine = engine
        self.mode: AccompanimentMode = mode
        self.raga: RagaDefinition = get_raga(raga) if isinstance(raga, str) else raga
        self._transitions = build_transition_weights(self.raga)
        self.tuning = "equal" if tuning == "equal" else "just"
        self.swara_mapper = SwaraMapper(tuning=self.tuning)  # type: ignore[arg-type]
        self.tonic_hz = tonic_hz
        self.enable_drone = bool(enable_drone)
        self.min_confidence = float(min_confidence)
        self.onset_confirm_frames = int(max(1, onset_confirm_frames))
        self.hold_unvoiced_s = float(max(0.0, hold_unvoiced_s))
        self.self_echo_guard = bool(self_echo_guard)
        self.volume_scale = float(max(0.1, min(1.0, volume_scale)))
        self.support_delay_s = float(max(0.0, min(0.18, support_delay_s)))

        # Voice / key tracking
        self._enabled = True
        self._voiced_streak = 0
        self._last_voiced_t: Optional[float] = None
        self._last_freq_hz = 0.0
        self._lead_key: Optional[int] = None
        self._prev_lead_key: Optional[int] = None
        self._lead_key_since_s: float = 0.0
        self._cand_key: Optional[int] = None
        self._cand_key_streak: int = 0
        self._real_key_hz_buf: deque[float] = deque(maxlen=9)  # ~52 ms responsive median window
        self._support_key: Optional[int] = None
        self._support_swara: Optional[str] = None
        self._support_since_s: float = 0.0
        self._drone_key: Optional[int] = None
        self._drone_hz: float = 0.0
        self._cont_active = False

        # Short rolling melodic context (for direction, shadow lag, and avoiding robotic copying)
        self._recent_cents: deque[tuple[float, float]] = deque(maxlen=40)
        self._recent_swaras: deque[str] = deque(maxlen=16)
        self._recent_raw_hz: deque[float] = deque(maxlen=6)
        self._swara_hold_start_s: float = 0.0
        self._last_raga_swara: Optional[str] = None
        self._last_raga_hz: float = 0.0
        self._smoothed_vel: float = 0.65
        self._phrase_phase: float = 0.0
        self._last_status = self._make_status("idle", None, 0.0, "normal", "silent")

    @property
    def status(self) -> LiveAccompanimentStatus:
        return self._last_status

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_mode(self, mode: AccompanimentMode) -> None:
        if mode not in ("melody_following", "intelligent_accompaniment", "real_keys"):
            raise ValueError(f"Unsupported accompaniment mode: {mode!r}")
        if mode != self.mode:
            self.release_melodic_voices()
            self.mode = mode

    def set_raga(self, raga: str | RagaDefinition) -> None:
        self.raga = get_raga(raga) if isinstance(raga, str) else raga
        self._transitions = build_transition_weights(self.raga)

    def set_drone_enabled(self, enabled: bool) -> None:
        self.enable_drone = bool(enabled)
        if not self.enable_drone:
            self._release_drone()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self.release_all()

    def _make_status(
        self,
        direction: str,
        cur_swara: Optional[str],
        lead_hz: float,
        taal_accent: str,
        action: str,
    ) -> LiveAccompanimentStatus:
        return LiveAccompanimentStatus(
            mode=self.mode,
            active=(lead_hz > 25.0 or self._drone_key is not None or self._support_key is not None),
            melodic_direction=direction,
            current_swara=cur_swara,
            lead_note_hz=round(lead_hz, 2),
            support_swara=self._support_swara,
            drone_active=(self._drone_key is not None),
            taal_accent=taal_accent,
            action=action,
        )

    def _release_drone(self) -> None:
        if self._drone_key is not None:
            self.engine.note_off(self._drone_key)
            self._drone_key = None
            self._drone_hz = 0.0

    def _release_support(self) -> None:
        if self._support_key is not None:
            self.engine.note_off(self._support_key)
            self._support_key = None
            self._support_swara = None

    def release_melodic_voices(self) -> None:
        """Stop lead & supporting voices cleanly without abruptly dropping a warm Sa drone."""
        if self._lead_key is not None:
            self.engine.note_off(self._lead_key)
            self._lead_key = None
        if self._cont_active:
            self.engine.set_continuous_pitch(self._last_freq_hz, gate=False)
            self._cont_active = False
        self._release_support()

    def release_all(self) -> None:
        self.release_melodic_voices()
        self._release_drone()
        self._voiced_streak = 0
        self._last_raga_swara = None

    def reset(self) -> None:
        self.release_all()
        self._recent_cents.clear()
        self._recent_swaras.clear()
        self._recent_raw_hz.clear()
        self._real_key_hz_buf.clear()
        self._prev_lead_key = None
        self._cand_key = None
        self._cand_key_streak = 0
        self._last_voiced_t = None
        self._last_freq_hz = 0.0
        self._last_raga_hz = 0.0
        self._swara_hold_start_s = 0.0
        self._phrase_phase = 0.0
        self._last_status = self._make_status("idle", None, 0.0, "normal", "silent")

    def _ensure_drone(self, sa_hz: Optional[float], taal_accent: str) -> None:
        if not self.enable_drone or sa_hz is None or sa_hz <= 25.0:
            self._release_drone()
            return
        # Mandra Sa (one octave below singing Sa) gives warm, authentic tanpura-like support
        target_hz = sa_hz * 0.5
        if target_hz < 52.0:
            # Avoid sub-audible mud on very deep male basses
            target_hz = sa_hz
        midi = int(round(69.0 + 12.0 * math.log2(max(target_hz, 25.0) / 440.0)))
        if self._drone_key != midi or abs(target_hz - self._drone_hz) > 2.0:
            self._release_drone()
            drone_vel = 0.24 if taal_accent == "KHALI" else (0.33 if taal_accent == "SAM" else 0.28)
            self.engine.note_on(midi, velocity=drone_vel * self.volume_scale, freq_hz_override=target_hz)
            self._drone_key = midi
            self._drone_hz = target_hz

    def _taal_dynamics(self, taal_state: Optional[TaalState]) -> tuple[str, float]:
        """Return `(accent_label, velocity_multiplier)` synced to live tabla cycle."""
        if taal_state is None or not taal_state.locked:
            return "normal", 1.0
        marker = taal_state.marker
        if marker == "SAM":
            return "SAM", 1.14
        if marker == "TALI":
            return "TALI", 1.05
        if marker == "KHALI":
            return "KHALI", 0.84
        return "normal", 0.96

    def _melodic_direction(self, now_s: float) -> str:
        """Estimate short-horizon melodic direction from recent unquantized pitch contour."""
        pts = [c for t, c in self._recent_cents if (now_s - t) <= 0.35]
        if len(pts) < 4:
            return "steady"
        delta = pts[-1] - pts[0]
        if delta > 45.0:
            return "ascending"
        if delta < -45.0:
            return "descending"
        return "steady"

    def _map_to_raga_swara(self, freq_hz: float, sa_hz: float, direction: str) -> tuple[str, float, int]:
        """Project singer's pitch onto the nearest *allowed* swara of the selected raga."""
        reading = self.swara_mapper.map_frequency(freq_hz, sa_hz)
        sym = reading.display_symbol
        base = strip_saptak(sym)
        if base in self.raga.allowed_swaras:
            target_hz = sa_hz * (2.0 ** ((reading.saptak * 1200.0 + reading.target_cents) / 1200.0))
            kid = reading.saptak * 12 + reading.swara_index + 60
            return sym, target_hz, kid

        # Choose the closest allowed raga swara in cents (respecting direction on ties!)
        cents_from_sa = 1200.0 * math.log2(max(freq_hz, 20.0) / max(sa_hz, 20.0))
        sa_midi = int(round(69.0 + 12.0 * math.log2(max(sa_hz, 25.0) / 440.0)))
        best: Optional[tuple[float, str, float, int]] = None
        for sap in (-1, 0, 1):
            for allowed in self.raga.allowed_swaras:
                prefix = "." * abs(sap) if sap < 0 else ""
                suffix = "'" * sap if sap > 0 else ""
                cand = f"{prefix}{allowed}{suffix}"
                cand_c = symbol_to_cents(cand, tuning=self.tuning)
                diff = cand_c - cents_from_sa
                score = abs(diff)
                # Slight directional preference (follow singer's upward/downward push)
                if direction == "ascending" and diff > 0:
                    score -= 10.0
                elif direction == "descending" and diff < 0:
                    score -= 10.0
                if best is None or score < best[0]:
                    hz = symbol_to_hz(cand, sa_hz, tuning=self.tuning)
                    kid = symbol_to_key_id(cand, sa_midi)
                    best = (score, cand, hz, kid)
        assert best is not None
        return best[1], best[2], best[3]

    def _choose_support_swara(self, main_sym: str, direction: str) -> Optional[str]:
        """Choose a tasteful, non-duplicate supporting swara (like a human harmonium sathi).

        Avoids mechanically copying the singer's exact pitch: favors *Pa*, *Sa*, *vadi*,
        *samvadi*, or a smooth next-step *raga* harmony tone below/beside the melody.
        """
        base = strip_saptak(main_sym)
        # On Sa -> gently support with mandra Pa (if allowed) or stay pure on drone
        if base == "S":
            return ".P" if "P" in self.raga.allowed_swaras else None
        # On Pa -> anchor with Sa
        if base == "P":
            return "S"
        # On Vadi -> gentle Samvadi or Sa echo
        if base == self.raga.vadi:
            return "S" if direction == "descending" else (self.raga.samvadi if self.raga.samvadi != base else "S")
        # Otherwise pick a gentle consonance from the raga (Pa, Sa, or vadi)
        if base in ("G", "g", "R", "r"):
            return "S"
        if base in ("M", "m", "D", "d", "N", "n"):
            return "P" if "P" in self.raga.allowed_swaras else "S"
        # Fallback: look up strongest raga transition neighbor
        opts = self._transitions.get(main_sym)
        if opts:
            return max(opts.items(), key=lambda kv: kv[1])[0]
        return "S"

    def _safe_harmonium_hz(self, freq_hz: float) -> float:
        """Keep harmonium output in a warm, natural acoustic register (never shrill 700+ Hz squeals!).

        Octave-folds extreme high spikes (`> 460 Hz`) or sub-bass rumble (`< 55 Hz`)
        into `[65 .. 460 Hz]`, close to our real recorded harmonium bank (`E1..E4`).
        """
        hz = float(freq_hz)
        if hz <= 0.0:
            return 0.0
        while hz > 460.0:
            hz *= 0.5
        while hz < 55.0:
            hz *= 2.0
        return hz

    def _is_feedback_chatter(self, incoming_hz: float) -> bool:
        """Detect violent alternating octave-jump chatter (classic open-speaker feedback!)."""
        self._recent_raw_hz.append(incoming_hz)
        if len(self._recent_raw_hz) < 4:
            return False
        vals = list(self._recent_raw_hz)[-4:]
        # Count jumps larger than 1000 cents (~1 octave) in the last 4 frames
        big_jumps = sum(
            1 for a, b in zip(vals, vals[1:])
            if a > 25.0 and b > 25.0 and abs(1200.0 * math.log2(b / a)) > 1000.0
        )
        return big_jumps >= 2

    def _is_likely_echo(self, incoming_hz: float) -> bool:
        if not self.self_echo_guard:
            return False
        # Block speaker-to-mic harmonic/whistle bleed from active lead voice
        if self._last_freq_hz > 25.0 and (self._cont_active or self._lead_key is not None):
            ratio = incoming_hz / self._last_freq_hz
            for target_r in (2.0, 3.0):
                if abs(1200.0 * math.log2(ratio / target_r)) <= 24.0:
                    return True
        # Also block shrill high harmonics (> 520 Hz) bleeding off the active drone
        if self._drone_hz > 25.0 and incoming_hz > 520.0:
            ratio_d = incoming_hz / self._drone_hz
            nearest_h = round(ratio_d)
            if 4 <= nearest_h <= 10 and abs(1200.0 * math.log2(ratio_d / nearest_h)) <= 30.0:
                return True
        return False

    def _expressive_velocity(self, point: TrajectoryPoint, taal_mul: float, base_level: float = 0.72) -> float:
        self._phrase_phase += 0.0058
        breath = 0.05 * math.sin(2.0 * math.pi * 0.45 * self._phrase_phase)
        slope_boost = max(-0.08, min(0.10, point.velocity_cents_per_s / 1800.0))
        conf_scale = 0.78 + 0.22 * max(0.0, min(1.0, point.confidence))
        raw = base_level * conf_scale * taal_mul + breath + slope_boost
        target = max(0.22, min(0.95, raw * self.volume_scale))
        self._smoothed_vel = 0.78 * self._smoothed_vel + 0.22 * target
        return self._smoothed_vel

    def update(
        self,
        point: TrajectoryPoint,
        sa_hz: Optional[float] = None,
        taal_state: Optional[TaalState] = None,
    ) -> LiveAccompanimentStatus:
        """Update simultaneous harmonium accompaniment from one live vocal frame."""
        if not self._enabled:
            self._last_status = self._make_status("idle", None, 0.0, "normal", "yielded_to_ai")
            return self._last_status

        now_s = point.timestamp_s
        use_sa = sa_hz or point.sa_hz or self.tonic_hz
        taal_accent, taal_mul = self._taal_dynamics(taal_state)

        # Keep gentle mandra Sa drone warm while tonic is known & singer is active/briefly resting
        eff_min_conf = max(self.min_confidence, 0.68) if self.mode == "real_keys" else self.min_confidence
        is_voiced = bool(
            point.voiced
            and point.smoothed_f0_hz > 25.0
            and point.confidence >= eff_min_conf
        )

        if is_voiced:
            self._voiced_streak += 1
            if self._voiced_streak < self.onset_confirm_frames:
                self._last_status = self._make_status(
                    self._melodic_direction(now_s), point.display_symbol, self._last_freq_hz, taal_accent, "confirming_onset"
                )
                return self._last_status

            if self._voiced_streak > self.onset_confirm_frames and self._is_likely_echo(point.smoothed_f0_hz):
                self._last_voiced_t = now_s
                return self._last_status

            if self._is_feedback_chatter(point.smoothed_f0_hz):
                # Mute melodic voice briefly rather than shrieking on speaker-to-mic feedback!
                self.release_melodic_voices()
                self._last_status = self._make_status("idle", point.display_symbol, 0.0, taal_accent, "feedback_suppressed")
                return self._last_status

            self._last_voiced_t = now_s
            self._ensure_drone(use_sa, taal_accent)

            cents_from_sa = (
                1200.0 * math.log2(point.smoothed_f0_hz / use_sa)
                if (use_sa and use_sa > 25.0)
                else 0.0
            )
            self._recent_cents.append((now_s, cents_from_sa))
            direction = self._melodic_direction(now_s)

            # ---- MODE C: REAL HARMONIUM KEYS (rock-steady, zero pa-ma-pa-ma ping-pong!) ----
            if self.mode == "real_keys":
                if self._cont_active:
                    self.engine.set_continuous_pitch(self._last_freq_hz, gate=False)
                    self._cont_active = False
                self._release_support()
                if hasattr(self.engine, "set_bellows"):
                    self.engine.set_bellows(1.0)

                safe_hz = self._safe_harmonium_hz(point.smoothed_f0_hz)
                # Use the median of recent voiced frames (~90 ms) so vibrato, shruti drift,
                # and trailing-breath sags NEVER flip between adjacent keys!
                self._real_key_hz_buf.append(safe_hz)
                stable_vals = sorted(self._real_key_hz_buf)
                med_hz = stable_vals[len(stable_vals) // 2]

                target_midi = int(round(69.0 + 12.0 * math.log2(max(med_hz, 25.0) / 440.0)))
                # Octave-fold cleanly into warm real recorded vocal keys C2 (36) .. E4 (64)
                while target_midi > 64:
                    target_midi -= 12
                while target_midi < 36:
                    target_midi += 12
                key_hz = 440.0 * (2.0 ** ((target_midi - 69.0) / 12.0))

                if target_midi == self._cand_key:
                    self._cand_key_streak += 1
                else:
                    self._cand_key = target_midi
                    self._cand_key_streak = 1

                switch_ok = False
                if self._lead_key is None:
                    # Wait for steady onset confirmation before first press
                    if self._cand_key_streak >= max(self.onset_confirm_frames, 3):
                        switch_ok = True
                elif target_midi != self._lead_key:
                    held_s = now_s - self._lead_key_since_s
                    prev_hz = 440.0 * (2.0 ** ((self._lead_key - 69.0) / 12.0))
                    dist_prev = abs(1200.0 * math.log2(max(med_hz, 25.0) / prev_hz))
                    # Anti ping-pong guard: reversing straight back to the previous key
                    # (e.g. Pa -> ma -> Pa) within 0.55s requires a clear full-note move!
                    is_ping_pong = (target_midi == self._prev_lead_key) and (held_s < 0.55)
                    req_dist = 105.0 if is_ping_pong else 82.0
                    req_streak = 9 if is_ping_pong else 4
                    req_hold = 0.22 if is_ping_pong else 0.09
                    if held_s >= req_hold and self._cand_key_streak >= req_streak and dist_prev >= req_dist:
                        switch_ok = True

                if switch_ok:
                    if self._lead_key is not None:
                        self.engine.note_off(self._lead_key)
                        self._prev_lead_key = self._lead_key
                    # Steady calm volume (no pumping/fluctuation on every key hit!)
                    steady_vel = max(0.30, min(0.92, 0.82 * self.volume_scale))
                    self.engine.note_on(target_midi, velocity=steady_vel, freq_hz_override=None)
                    self._lead_key = target_midi
                    self._lead_key_since_s = now_s
                    self._last_freq_hz = key_hz

                self._last_status = self._make_status(
                    direction, point.display_symbol, self._last_freq_hz, taal_accent, "real_key_pressed"
                )
                return self._last_status

            # ---- MODE A: MELODY FOLLOWING (continuous, unquantized, zero autotune) ----
            if self.mode == "melody_following":
                if self._lead_key is not None:
                    self.engine.note_off(self._lead_key)
                    self._lead_key = None
                self._release_support()

                vel = self._expressive_velocity(point, taal_mul, base_level=0.78)
                freq_hz = self._safe_harmonium_hz(point.smoothed_f0_hz)
                # Gentle anti-glitch guard against impossible single-hop leaps (> 900c)
                if self._cont_active and self._last_freq_hz > 25.0:
                    jump_c = 1200.0 * math.log2(freq_hz / self._last_freq_hz)
                    if abs(jump_c) > 900.0:
                        freq_hz = self._last_freq_hz * (2.0 ** (math.copysign(300.0, jump_c) / 1200.0))
                self._last_freq_hz = freq_hz
                self._cont_active = True
                self.engine.set_continuous_pitch(freq_hz, gate=True, velocity=vel)
                self._last_status = self._make_status(
                    direction, point.display_symbol, freq_hz, taal_accent, "continuous_follow"
                )
                return self._last_status

            # ---- MODE B: INTELLIGENT ACCOMPANIMENT (simultaneous human-like sathi!) ----
            # If tonic isn't locked yet, smoothly shadow unquantized pitch instead of staying silent!
            if use_sa is None or use_sa <= 25.0:
                vel = self._expressive_velocity(point, taal_mul, base_level=0.66)
                self._last_freq_hz = point.smoothed_f0_hz
                self._cont_active = True
                self.engine.set_continuous_pitch(point.smoothed_f0_hz, gate=True, velocity=vel)
                self._last_status = self._make_status(
                    direction, point.display_symbol, point.smoothed_f0_hz, taal_accent, "calibrating_shadow"
                )
                return self._last_status

            raga_sym, raga_hz, raga_kid = self._map_to_raga_swara(point.smoothed_f0_hz, use_sa, direction)
            vel = self._expressive_velocity(point, taal_mul, base_level=0.70)

            # Fast ornament / glide detection: preserve continuous meend/andolan/kan directly!
            fast_glide = abs(point.velocity_cents_per_s) >= 240.0
            in_tune_deviation = abs(1200.0 * math.log2(max(point.smoothed_f0_hz, 20.0) / max(raga_hz, 20.0)))

            if raga_sym != self._last_raga_swara:
                self._last_raga_swara = raga_sym
                self._swara_hold_start_s = now_s
                self._recent_swaras.append(raga_sym)

            hold_dur = now_s - self._swara_hold_start_s

            if fast_glide:
                # Follow authentic meend / gamak / kan smoothly without stepping or shrieking!
                if self._lead_key is not None:
                    self.engine.note_off(self._lead_key)
                    self._lead_key = None
                safe_hz = self._safe_harmonium_hz(point.smoothed_f0_hz)
                self._last_freq_hz = safe_hz
                self._cont_active = True
                self.engine.set_continuous_pitch(safe_hz, gate=True, velocity=vel * 0.90)
                action = "ornament_shadow"
            else:
                # Blend naturally near the singer's raga swara (keeps organic microtonal breath
                # instead of rigid 12-TET autotune — only nudges stray off-raga wobble gently!)
                if self._cont_active:
                    self.engine.set_continuous_pitch(self._last_freq_hz or raga_hz, gate=False)
                    self._cont_active = False
                blend_hz = self._safe_harmonium_hz(
                    point.smoothed_f0_hz
                    if in_tune_deviation <= 32.0
                    else (0.65 * raga_hz + 0.35 * point.smoothed_f0_hz)
                )
                # Slightly softer shadow key when vocalist is on the same swara
                if self._lead_key != raga_kid:
                    if self._lead_key is not None:
                        self.engine.note_off(self._lead_key)
                    self.engine.note_on(raga_kid, velocity=vel * 0.88, freq_hz_override=blend_hz)
                    self._lead_key = raga_kid
                self._last_freq_hz = blend_hz
                self._last_raga_hz = raga_hz
                action = "raga_shadow"

            # Add tasteful non-duplicate supporting note on sustained notes (or Sam/Tali beats!)
            want_support = (hold_dur >= max(0.18, self.support_delay_s)) or (taal_accent in ("SAM", "TALI"))
            if want_support and self._last_raga_swara is not None:
                sup_sym = self._choose_support_swara(self._last_raga_swara, direction)
                if sup_sym is not None and strip_saptak(sup_sym) != strip_saptak(self._last_raga_swara):
                    sa_midi = int(round(69.0 + 12.0 * math.log2(max(use_sa, 25.0) / 440.0)))
                    sup_kid = symbol_to_key_id(sup_sym, sa_midi)
                    sup_hz = symbol_to_hz(sup_sym, use_sa, tuning=self.tuning)
                    if sup_kid != self._support_key:
                        self._release_support()
                        sup_vel = vel * (0.42 if taal_accent == "KHALI" else (0.58 if taal_accent == "SAM" else 0.50))
                        self.engine.note_on(sup_kid, velocity=sup_vel, freq_hz_override=sup_hz)
                        self._support_key = sup_kid
                        self._support_swara = sup_sym
                        self._support_since_s = now_s
                    action = "sathi_support"
                else:
                    self._release_support()
            elif hold_dur < 0.08:
                # Release old support briefly on fast fresh swara leaps for crisp articulation
                self._release_support()

            # Expressive bellows modulation driven by taal + phrase velocity
            if hasattr(self.engine, "set_bellows"):
                self.engine.set_bellows(max(0.72, min(1.18, 0.94 * taal_mul + (0.06 if direction == "ascending" else -0.02))))

            self._last_status = self._make_status(
                direction, raga_sym, self._last_freq_hz, taal_accent, action
            )
            return self._last_status

        # Unvoiced / pause:
        # In `real_keys` mode, hold the last sung note (e.g. Pa) continuously until the
        # singer actually sings the next note!
        self._voiced_streak = 0
        self._cand_key = None
        self._cand_key_streak = 0
        if self.mode == "real_keys" and self._lead_key is not None:
            self._real_key_hz_buf.clear()
            self._last_status = self._make_status(
                "steady", self._last_raga_swara, self._last_freq_hz, taal_accent, "holding_last_note"
            )
            return self._last_status

        still_holding = (
            self._last_voiced_t is not None
            and (now_s - self._last_voiced_t) <= self.hold_unvoiced_s
            and self._last_freq_hz > 25.0
        )
        if not still_holding:
            self._real_key_hz_buf.clear()
            self._prev_lead_key = None
            self.release_melodic_voices()
            # Keep soft drone breathing during short pauses (< 1.5s) for continuous musical bed
            if self._last_voiced_t is None or (now_s - self._last_voiced_t) > 1.5:
                self._release_drone()
            action = "holding_drone" if self._drone_key is not None else "silent"
            self._last_status = self._make_status("idle", None, 0.0, taal_accent, action)
        else:
            self._last_status = self._make_status(
                "steady", self._last_raga_swara, self._last_freq_hz, taal_accent, "micro_hold"
            )
        return self._last_status
