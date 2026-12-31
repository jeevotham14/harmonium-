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
        samples = self.engine.render(frames)
        outdata[:, 0] = samples
        if outdata.shape[1] > 1:
            outdata[:, 1] = samples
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
) -> Path:
    """Render an authentic-style Raag Yaman harmonium demo WAV + continuous bend showcase."""
    import soundfile as sf

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    engine = HarmoniumEngine(
        sample_rate=sample_rate,
        register=register,
        volume=volume,
        timbre=timbre,
    )

    # Part 1 (0.0 - 5.4 s): Articulated Raag Yaman phrase (.N R G M | P - | M G R S)
    # with subtle key releases + warm Sa-Pa bass harmony (real harmonium feel!)
    sa_midi = 69.0 + 12.0 * math.log2(sa_hz / 440.0)
    sa_key = int(round(sa_midi))
    pa_bass_key = sa_key - 5  # Mandra Pa

    # (start_s, end_s, semitone_offset_from_sa, velocity)
    yaman_notes = [
        (0.05, 0.70, -1, 0.85),   # .Ni
        (0.76, 1.38,  2, 0.88),   # Re
        (1.44, 2.08,  4, 0.90),   # Ga
        (2.14, 2.75,  6, 0.88),   # Tivra Ma
        (2.82, 3.65,  7, 0.92),   # Pa (hold)
        (3.72, 4.18,  6, 0.86),   # Tivra Ma
        (4.23, 4.65,  4, 0.86),   # Ga
        (4.70, 5.10,  2, 0.85),   # Re
        (5.16, 6.20,  0, 0.92),   # Sa (resolve)
    ]

    total_s = 8.4
    total_blocks = int(math.ceil((total_s * sample_rate) / block_size))
    chunks: list[np.ndarray] = []
    active_key: Optional[int] = None
    drone_on = False

    for b in range(total_blocks):
        t = (b * block_size) / float(sample_rate)
        if t < 6.35:
            # Gentle Sa drone key held subtly underneath Yaman phrase
            if not drone_on and t >= 0.05:
                engine.note_on(sa_key - 12, velocity=0.45)
                drone_on = True
            if t >= 2.82 and t < 3.65:
                engine.note_on(pa_bass_key, velocity=0.35)
            elif t >= 3.65:
                engine.note_off(pa_bass_key)

            desired = next(
                ((sa_key + off, vel) for s, e, off, vel in yaman_notes if s <= t < e),
                None,
            )
            desired_key = desired[0] if desired else None
            if desired_key != active_key:
                if active_key is not None:
                    engine.note_off(active_key)
                if desired is not None:
                    engine.note_on(desired[0], velocity=desired[1])
                active_key = desired_key
        else:
            if active_key is not None:
                engine.note_off(active_key)
                active_key = None
            if drone_on:
                engine.note_off(sa_key - 12)
                drone_on = False

            # Part 2 (6.35 - 8.4 s): Continuous pitch bend showcase (Sa -> (Ga kan) -> Re)
            if t < 7.9:
                c = float(
                    np.interp(
                        t,
                        [6.35, 6.70, 6.82, 6.94, 7.90],
                        [0.0, 0.0, 386.31, 203.91, 203.91],
                    )
                )
                engine.set_continuous_pitch(sa_hz * (2.0 ** (c / 1200.0)), gate=True, velocity=0.86)
            else:
                engine.set_continuous_pitch(sa_hz, gate=False)

        chunks.append(engine.render(block_size))

    audio = np.concatenate(chunks)
    sf.write(str(out), audio, sample_rate)
    return out
