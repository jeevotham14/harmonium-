"""Real-time dual-input audio capture manager.

Supports three real hardware modes:
1. `separate`: Two independent InputStreams (e.g., two USB microphones).
2. `shared`: One multichannel InputStream demuxed into two ring buffers
   (e.g., 2+ channel audio interface or stereo laptop array).
3. `singer_only`: Single microphone capture for early vocal validation
   (tabla stream is explicitly marked disabled).

Callbacks never block, never allocate heap arrays unnecessarily, never log,
and never perform DSP beyond channel extraction and ring-buffer copying.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config.settings import AudioConfig
from .devices import AudioDeviceInfo, _require_sounddevice, resolve_input_device
from .ring_buffer import RingBufferStats, SPSCRingBuffer


@dataclass(frozen=True)
class StreamDiagnostics:
    role: str
    enabled: bool
    mode: str
    device_name: str
    device_index: Optional[int]
    channel: int
    callback_count: int
    status_overflows: int
    status_other: int
    reported_latency_ms: float
    buffer_stats: RingBufferStats


@dataclass(frozen=True)
class DualCaptureDiagnostics:
    mode: str
    sample_rate: int
    block_size: int
    singer: StreamDiagnostics
    tabla: StreamDiagnostics
    sample_drift_ms: Optional[float]


class DualAudioCapture:
    """Manages simultaneous non-blocking capture for singer and tabla inputs."""

    def __init__(
        self,
        config: AudioConfig,
        singer_only: bool = False,
        tabla_enabled: bool = True,
    ) -> None:
        self.config = config
        self.config.validate()
        self.singer_only = bool(singer_only or not tabla_enabled)

        capacity = int(round(config.sample_rate * config.ring_buffer_seconds))
        self.singer_buffer = SPSCRingBuffer(capacity)
        self.tabla_buffer = SPSCRingBuffer(capacity)

        self._singer_info: Optional[AudioDeviceInfo] = None
        self._tabla_info: Optional[AudioDeviceInfo] = None
        self._mode: str = "uninitialized"

        self._singer_stream = None
        self._tabla_stream = None
        self._shared_stream = None
        self._running = False

        # Callback telemetry (updated strictly by simple integer increments)
        self._singer_callbacks = 0
        self._singer_status_overflows = 0
        self._singer_status_other = 0
        self._singer_latency_s = 0.0

        self._tabla_callbacks = 0
        self._tabla_status_overflows = 0
        self._tabla_status_other = 0
        self._tabla_latency_s = 0.0

        self._singer_ch = config.singer_channel
        self._tabla_ch = config.tabla_channel

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def running(self) -> bool:
        return self._running

    @property
    def singer_device(self) -> Optional[AudioDeviceInfo]:
        return self._singer_info

    @property
    def tabla_device(self) -> Optional[AudioDeviceInfo]:
        return self._tabla_info

    def plan_topology(self) -> tuple[str, AudioDeviceInfo, Optional[AudioDeviceInfo], int, int]:
        """Resolve devices and determine capture mode without opening hardware."""
        singer_info = resolve_input_device(self.config.singer_device)
        singer_ch = self.config.singer_channel
        if singer_ch >= singer_info.max_input_channels:
            raise ValueError(
                f"Singer channel {singer_ch} out of range for device "
                f"[{singer_info.index}] {singer_info.name!r} "
                f"(has {singer_info.max_input_channels} input channel(s))."
            )

        if self.singer_only:
            return "singer_only", singer_info, None, singer_ch, -1

        tabla_info = resolve_input_device(self.config.tabla_device)
        tabla_ch = self.config.tabla_channel

        # Auto-fallback: if both roles resolve to a mono device (separate mics),
        # keep separate mode; if same device index, use single shared multichannel stream!
        if tabla_info.index == singer_info.index:
            if singer_info.max_input_channels < 2:
                raise ValueError(
                    f"Both singer and tabla resolved to single-channel device "
                    f"[{singer_info.index}] {singer_info.name!r}. "
                    f"Select a second microphone with --tabla-device, use a 2+ channel "
                    f"audio interface, or pass --singer-only."
                )
            if tabla_ch == singer_ch:
                tabla_ch = 1 if singer_ch == 0 else 0
            if tabla_ch >= singer_info.max_input_channels:
                raise ValueError(
                    f"Tabla channel {tabla_ch} out of range for shared device "
                    f"[{singer_info.index}] {singer_info.name!r} "
                    f"(has {singer_info.max_input_channels} input channel(s))."
                )
            return "shared", singer_info, tabla_info, singer_ch, tabla_ch

        if tabla_ch >= tabla_info.max_input_channels:
            # Common ergonomic case: user specifies separate mono tabla mic with default tabla_channel=1
            if tabla_info.max_input_channels == 1 and self.config.tabla_channel == 1:
                tabla_ch = 0
            else:
                raise ValueError(
                    f"Tabla channel {tabla_ch} out of range for device "
                    f"[{tabla_info.index}] {tabla_info.name!r} "
                    f"(has {tabla_info.max_input_channels} input channel(s))."
                )

        return "separate", singer_info, tabla_info, singer_ch, tabla_ch

    def _make_single_callback(self, role: str, channel: int):
        target_buf = self.singer_buffer if role == "singer" else self.tabla_buffer

        def _callback(indata: np.ndarray, frames: int, time_info, status) -> None:  # noqa: ARG001
            ts = time.perf_counter()
            if status:
                if status.input_overflow:
                    if role == "singer":
                        self._singer_status_overflows += 1
                    else:
                        self._tabla_status_overflows += 1
                else:
                    if role == "singer":
                        self._singer_status_other += 1
                    else:
                        self._tabla_status_other += 1
            if role == "singer":
                self._singer_callbacks += 1
            else:
                self._tabla_callbacks += 1
            target_buf.write(indata[:, channel], timestamp=ts)

        return _callback

    def _make_shared_callback(self, singer_ch: int, tabla_ch: int):
        singer_buf = self.singer_buffer
        tabla_buf = self.tabla_buffer

        def _callback(indata: np.ndarray, frames: int, time_info, status) -> None:  # noqa: ARG001
            ts = time.perf_counter()
            if status:
                if status.input_overflow:
                    self._singer_status_overflows += 1
                    self._tabla_status_overflows += 1
                else:
                    self._singer_status_other += 1
                    self._tabla_status_other += 1
            self._singer_callbacks += 1
            self._tabla_callbacks += 1
            singer_buf.write(indata[:, singer_ch], timestamp=ts)
            tabla_buf.write(indata[:, tabla_ch], timestamp=ts)

        return _callback

    def start(self) -> None:
        if self._running:
            return
        sd = _require_sounddevice()
        mode, singer_info, tabla_info, singer_ch, tabla_ch = self.plan_topology()
        self._mode = mode
        self._singer_info = singer_info
        self._tabla_info = tabla_info
        self._singer_ch = singer_ch
        self._tabla_ch = tabla_ch

        self.singer_buffer.reset()
        self.tabla_buffer.reset()
        self._singer_callbacks = 0
        self._singer_status_overflows = 0
        self._singer_status_other = 0
        self._tabla_callbacks = 0
        self._tabla_status_overflows = 0
        self._tabla_status_other = 0

        sr = self.config.sample_rate
        bs = self.config.block_size
        latency = self.config.latency_hint

        try:
            if mode == "shared":
                channels = max(singer_ch, tabla_ch) + 1
                self._shared_stream = sd.InputStream(
                    device=singer_info.index,
                    channels=channels,
                    samplerate=sr,
                    blocksize=bs,
                    dtype="float32",
                    latency=latency,
                    callback=self._make_shared_callback(singer_ch, tabla_ch),
                )
                self._shared_stream.start()
                lat = float(self._shared_stream.latency)
                self._singer_latency_s = lat
                self._tabla_latency_s = lat
            elif mode == "singer_only":
                channels = singer_ch + 1
                self._singer_stream = sd.InputStream(
                    device=singer_info.index,
                    channels=channels,
                    samplerate=sr,
                    blocksize=bs,
                    dtype="float32",
                    latency=latency,
                    callback=self._make_single_callback("singer", singer_ch),
                )
                self._singer_stream.start()
                self._singer_latency_s = float(self._singer_stream.latency)
                self._tabla_latency_s = 0.0
            else:
                assert tabla_info is not None
                self._singer_stream = sd.InputStream(
                    device=singer_info.index,
                    channels=singer_ch + 1,
                    samplerate=sr,
                    blocksize=bs,
                    dtype="float32",
                    latency=latency,
                    callback=self._make_single_callback("singer", singer_ch),
                )
                self._tabla_stream = sd.InputStream(
                    device=tabla_info.index,
                    channels=tabla_ch + 1,
                    samplerate=sr,
                    blocksize=bs,
                    dtype="float32",
                    latency=latency,
                    callback=self._make_single_callback("tabla", tabla_ch),
                )
                self._singer_stream.start()
                self._tabla_stream.start()
                self._singer_latency_s = float(self._singer_stream.latency)
                self._tabla_latency_s = float(self._tabla_stream.latency)
        except Exception as exc:
            self.stop()
            raise RuntimeError(
                f"Failed to open audio stream(s) in '{mode}' mode "
                f"(sample_rate={sr}, block_size={bs}): {exc}"
            ) from exc

        self._running = True

    def stop(self) -> None:
        for stream_attr in ("_shared_stream", "_singer_stream", "_tabla_stream"):
            stream = getattr(self, stream_attr)
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
                setattr(self, stream_attr, None)
        self._running = False

    def diagnostics(self) -> DualCaptureDiagnostics:
        singer_buf_stats = self.singer_buffer.stats()
        tabla_buf_stats = self.tabla_buffer.stats()
        drift_ms: Optional[float] = None
        if self._mode in {"shared", "separate"}:
            drift_samples = singer_buf_stats.total_written - tabla_buf_stats.total_written
            drift_ms = (drift_samples / float(self.config.sample_rate)) * 1000.0

        return DualCaptureDiagnostics(
            mode=self._mode,
            sample_rate=self.config.sample_rate,
            block_size=self.config.block_size,
            singer=StreamDiagnostics(
                role="singer",
                enabled=self._singer_info is not None,
                mode=self._mode,
                device_name=self._singer_info.name if self._singer_info else "none",
                device_index=self._singer_info.index if self._singer_info else None,
                channel=self._singer_ch,
                callback_count=self._singer_callbacks,
                status_overflows=self._singer_status_overflows,
                status_other=self._singer_status_other,
                reported_latency_ms=self._singer_latency_s * 1000.0,
                buffer_stats=singer_buf_stats,
            ),
            tabla=StreamDiagnostics(
                role="tabla",
                enabled=self._tabla_info is not None,
                mode=self._mode if self._tabla_info is not None else "disabled",
                device_name=self._tabla_info.name if self._tabla_info else "disabled",
                device_index=self._tabla_info.index if self._tabla_info else None,
                channel=self._tabla_ch if self._tabla_info is not None else -1,
                callback_count=self._tabla_callbacks,
                status_overflows=self._tabla_status_overflows,
                status_other=self._tabla_status_other,
                reported_latency_ms=self._tabla_latency_s * 1000.0,
                buffer_stats=tabla_buf_stats,
            ),
            sample_drift_ms=drift_ms,
        )

    def __enter__(self) -> DualAudioCapture:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
