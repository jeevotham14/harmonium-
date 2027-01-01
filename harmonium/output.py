"""Low-latency non-blocking audio output stream for HarmoniumEngine."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .synth import HarmoniumEngine

try:
    import sounddevice as sd
except Exception as exc:  # pragma: no cover
    sd = None  # type: ignore[assignment]
    _SD_IMPORT_ERROR: Optional[Exception] = exc
else:
    _SD_IMPORT_ERROR = None

DeviceRef = Optional[Union[int, str]]


@dataclass(frozen=True)
class OutputDiagnostics:
    enabled: bool
    device_name: str
    device_index: Optional[int]
    sample_rate: int
    block_size: int
    callback_count: int
    status_underflows: int
    status_other: int
    reported_latency_ms: float
    render_mean_ms: float
    render_p95_ms: float
    render_max_ms: float


def _resolve_output_device(ref: DeviceRef) -> tuple[int, str]:
    if sd is None:
        raise RuntimeError(
            "sounddevice is required for live harmonium output. Install with: pip install sounddevice"
        ) from _SD_IMPORT_ERROR

    devices = sd.query_devices()
    if ref is None:
        default_out = sd.default.device[1]
        if default_out is None or default_out < 0:
            raise RuntimeError("No default output audio device found.")
        idx = int(default_out)
        return idx, str(devices[idx]["name"])

    if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
        idx = int(ref)
        if idx < 0 or idx >= len(devices):
            raise ValueError(f"Output device index {idx} out of range (0..{len(devices) - 1}).")
        if int(devices[idx]["max_output_channels"]) <= 0:
            raise ValueError(f"Device [{idx}] {devices[idx]['name']!r} has 0 output channels.")
        return idx, str(devices[idx]["name"])

    needle = ref.strip().lower()
    for idx, dev in enumerate(devices):
        if int(dev["max_output_channels"]) > 0 and needle in str(dev["name"]).lower():
            return idx, str(dev["name"])
    raise ValueError(f"No output audio device matching {ref!r}.")


class HarmoniumAudioOutput:
    """Streams HarmoniumEngine output via PortAudio with minimal callback overhead."""

    def __init__(
        self,
        engine: HarmoniumEngine,
        device: DeviceRef = None,
        block_size: int = 256,
        latency_hint: Union[str, float] = "low",
    ) -> None:
        self.engine = engine
        self.device_ref = device
        self.block_size = int(block_size)
        self.latency_hint = latency_hint

        self._stream = None
        self._running = False
        self._device_index: Optional[int] = None
        self._device_name = "none"

        self._callbacks = 0
        self._underflows = 0
        self._status_other = 0
        self._latency_s = 0.0
        self._render_times_ms: deque[float] = deque(maxlen=512)
        self._render_sum_ms = 0.0
        self._render_max_ms = 0.0

    @property
    def running(self) -> bool:
        return self._running

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:  # noqa: ARG001
        t0 = time.perf_counter()
        if status:
            if status.output_underflow:
                self._underflows += 1
            else:
                self._status_other += 1
        self._callbacks += 1
        try:
            samples = self.engine.render(frames)
            if samples.shape[0] != frames or not np.all(np.isfinite(samples)):
                outdata.fill(0.0)
            else:
                outdata[:, 0] = samples
                if outdata.shape[1] > 1:
                    outdata[:, 1] = samples
        except Exception:
            # Never allow an exception inside PortAudio's C callback to crash the process
            self._status_other += 1
            outdata.fill(0.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._render_sum_ms += dt_ms
        if dt_ms > self._render_max_ms:
            self._render_max_ms = dt_ms
        self._render_times_ms.append(dt_ms)

    def start(self) -> None:
        if self._running:
            return
        if sd is None:
            raise RuntimeError("sounddevice is not available.") from _SD_IMPORT_ERROR
        idx, name = _resolve_output_device(self.device_ref)
        self._device_index = idx
        self._device_name = name
        self._callbacks = 0
        self._underflows = 0
        self._status_other = 0
        self._render_times_ms.clear()
        self._render_sum_ms = 0.0
        self._render_max_ms = 0.0

        try:
            self._stream = sd.OutputStream(
                device=idx,
                channels=2,
                samplerate=self.engine.sample_rate,
                blocksize=self.block_size,
                dtype="float32",
                latency=self.latency_hint,
                callback=self._callback,
            )
            self._stream.start()
            self._latency_s = float(self._stream.latency)
        except Exception as exc:
            self.stop()
            raise RuntimeError(
                f"Failed to open harmonium output stream on [{idx}] {name!r} "
                f"(sr={self.engine.sample_rate}, block={self.block_size}): {exc}"
            ) from exc
        self._running = True

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._running = False

    def diagnostics(self) -> OutputDiagnostics:
        mean_ms = (self._render_sum_ms / self._callbacks) if self._callbacks > 0 else 0.0
        p95_ms = float(np.percentile(self._render_times_ms, 95)) if self._render_times_ms else 0.0
        return OutputDiagnostics(
            enabled=self._running,
            device_name=self._device_name,
            device_index=self._device_index,
            sample_rate=self.engine.sample_rate,
            block_size=self.block_size,
            callback_count=self._callbacks,
            status_underflows=self._underflows,
            status_other=self._status_other,
            reported_latency_ms=self._latency_s * 1000.0,
            render_mean_ms=mean_ms,
            render_p95_ms=p95_ms,
            render_max_ms=self._render_max_ms,
        )

    def __enter__(self) -> HarmoniumAudioOutput:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def render_demo_wav(
    output_path: str | Path,
    sa_hz: float = 240.0,
    sample_rate: int = 44100,
    register: str = "coupled_bm",
    volume: float = 0.72,
    timbre: float = 0.62,
    block_size: int = 256,
    sample_dir: Optional[str | Path] = None,
) -> Path:
    """Render an authentic Raag Yaman harmonium demo WAV (+ discrete kan tap).

    If `sample_dir` is provided (or contains real harmonium note WAVs), uses
    `SampledHarmonium` to play the real recorded acoustic harmonium reeds.
    """
    import soundfile as sf

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if sample_dir is not None and Path(sample_dir).is_dir():
        from .sampler import SampledHarmonium

        engine = SampledHarmonium(sample_dir=sample_dir, sample_rate=sample_rate, volume=volume)
    else:
        engine = HarmoniumEngine(
            sample_rate=sample_rate,
            register=register,
            volume=volume,
            timbre=timbre,
        )

    # Authentic Raag Yaman phrase in **Just Intonation** (NOT 12-TET!) with natural
    # phrase dynamics (crescendo toward Pa, gentle taper resolving to Sa), organic
    # key-overlap timing, and subtle bellows pumping across the phrase.
    ji_ratios = {
        "N_low": 15.0 / 16.0,
        "S": 1.0,
        "R": 9.0 / 8.0,
        "G": 5.0 / 4.0,
        "M": 45.0 / 32.0,  # Tivra Ma
        "P": 3.0 / 2.0,
    }
    sa_midi = 69.0 + 12.0 * math.log2(sa_hz / 440.0)
    sa_key = int(round(sa_midi))
    pa_bass_key = sa_key - 5

    # (start_s, end_s, key_id, freq_hz, velocity, bellows_pressure)
    yaman_notes = [
        (0.06, 0.74, sa_key - 1, sa_hz * ji_ratios["N_low"], 0.64, 0.88),  # .Ni (soft entry)
        (0.77, 1.40, sa_key + 2, sa_hz * ji_ratios["R"],     0.74, 0.94),  # Re
        (1.45, 2.12, sa_key + 4, sa_hz * ji_ratios["G"],     0.86, 1.02),  # Ga (bloom)
        (2.16, 2.74, sa_key + 6, sa_hz * ji_ratios["M"],     0.82, 1.04),  # Tivra Ma
        (2.79, 3.74, sa_key + 7, sa_hz * ji_ratios["P"],     0.96, 1.12),  # Pa (nyasa peak)
        (3.80, 4.22, sa_key + 6, sa_hz * ji_ratios["M"],     0.76, 0.98),  # Tivra Ma
        (4.26, 4.66, sa_key + 4, sa_hz * ji_ratios["G"],     0.71, 0.92),  # Ga
        (4.71, 5.13, sa_key + 2, sa_hz * ji_ratios["R"],     0.63, 0.86),  # Re (taper)
        (5.17, 6.08, sa_key,     sa_hz * ji_ratios["S"],     0.80, 0.90),  # Sa (resolve)
        # Authentic discrete harmonium kan tap: Sa · (Ga) · Re · Sa
        (6.28, 6.66, sa_key,     sa_hz * ji_ratios["S"],     0.72, 0.92),
        (6.67, 6.75, sa_key + 4, sa_hz * ji_ratios["G"],     0.58, 0.96),  # quick light (Ga) tap
        (6.77, 7.30, sa_key + 2, sa_hz * ji_ratios["R"],     0.79, 0.95),
        (7.35, 8.15, sa_key,     sa_hz * ji_ratios["S"],     0.68, 0.82),  # soft fade resolve
    ]

    total_s = 8.65
    total_blocks = int(math.ceil((total_s * sample_rate) / block_size))
    chunks: list[np.ndarray] = []
    active_key: Optional[int] = None
    drone_on = False
    pa_drone_on = False

    for b in range(total_blocks):
        t = (b * block_size) / float(sample_rate)
        if t < 8.18:
            if not drone_on and t >= 0.06:
                engine.note_on(sa_key - 12, velocity=0.38, freq_hz_override=sa_hz * 0.5)
                drone_on = True
            if 2.79 <= t < 3.74 and not pa_drone_on:
                engine.note_on(pa_bass_key, velocity=0.30, freq_hz_override=sa_hz * 0.75)
                pa_drone_on = True
            elif t >= 3.74 and pa_drone_on:
                engine.note_off(pa_bass_key)
                pa_drone_on = False

            desired = next(
                ((k, hz, vel, bel) for s, e, k, hz, vel, bel in yaman_notes if s <= t < e),
                None,
            )
            desired_key = desired[0] if desired else None
            if desired is not None:
                engine.set_bellows(desired[3])
            if desired_key != active_key:
                if active_key is not None:
                    engine.note_off(active_key)
                if desired is not None:
                    engine.note_on(desired[0], velocity=desired[2], freq_hz_override=desired[1])
                active_key = desired_key
        else:
            if active_key is not None:
                engine.note_off(active_key)
                active_key = None
            if pa_drone_on:
                engine.note_off(pa_bass_key)
                pa_drone_on = False
            if drone_on:
                engine.note_off(sa_key - 12)
                drone_on = False

        chunks.append(engine.render(block_size))

    audio = np.concatenate(chunks)
    sf.write(str(out), audio, sample_rate)
    return out
