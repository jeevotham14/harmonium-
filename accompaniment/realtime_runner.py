"""Dedicated background DSP & accompaniment worker thread (`RealtimeAudioEngine`).

Architecture:

    PortAudio Input Callbacks (Mic 1 & Mic 2 -> wait-free SPSC ring buffers)
        │
        ▼
    Dedicated DSP Worker Thread (never blocked by Rich UI / Streamlit!)
      Pitch Tracking → Tonic/Swara → Trajectory → Ornaments
      → Tabla/Taal Tracking → LiveAccompanist / Coordinator
        │
        ▼
    PortAudio Output Callback (separate OutputStream, real harmonium samples)

The UI thread only reads the latest immutable `SessionSnapshot` atomically.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

from audio.capture import DualAudioCapture, DualCaptureDiagnostics
from harmonium.output import HarmoniumAudioOutput, OutputDiagnostics
from .session import AccompanistSession, SessionSnapshot


@dataclass(frozen=True)
class WorkerStats:
    running: bool
    iterations: int
    loop_mean_ms: float
    loop_p95_ms: float
    loop_max_ms: float
    last_error: Optional[str]


class RealtimeAudioEngine:
    """Runs capture processing and harmonium accompaniment concurrently off the UI thread."""

    def __init__(
        self,
        capture: DualAudioCapture,
        session: AccompanistSession,
        harmonium_output: Optional[HarmoniumAudioOutput] = None,
        poll_interval_s: float = 0.002,
        record_callback=None,
    ) -> None:
        self.capture = capture
        self.session = session
        self.harmonium_output = harmonium_output
        self.poll_interval_s = float(max(0.0005, min(0.01, poll_interval_s)))
        self._record_callback = record_callback

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._start_time: float = 0.0

        self._latest_snapshot: Optional[SessionSnapshot] = None
        self._iterations: int = 0
        self._loop_sum_ms: float = 0.0
        self._loop_max_ms: float = 0.0
        self._loop_times_ms: deque[float] = deque(maxlen=512)
        self._last_error: Optional[str] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def elapsed_s(self) -> float:
        return (time.perf_counter() - self._start_time) if self._start_time > 0.0 else 0.0

    def latest_snapshot(self) -> Optional[SessionSnapshot]:
        with self._lock:
            return self._latest_snapshot

    def worker_stats(self) -> WorkerStats:
        with self._lock:
            n = self._iterations
            mean_ms = (self._loop_sum_ms / n) if n > 0 else 0.0
            if self._loop_times_ms:
                vals = sorted(self._loop_times_ms)
                p95_ms = vals[int(0.95 * (len(vals) - 1))]
            else:
                p95_ms = 0.0
            return WorkerStats(
                running=self.running,
                iterations=n,
                loop_mean_ms=round(mean_ms, 3),
                loop_p95_ms=round(p95_ms, 3),
                loop_max_ms=round(self._loop_max_ms, 3),
                last_error=self._last_error,
            )

    def capture_diagnostics(self) -> DualCaptureDiagnostics:
        return self.capture.diagnostics()

    def output_diagnostics(self) -> Optional[OutputDiagnostics]:
        return self.harmonium_output.diagnostics() if self.harmonium_output is not None else None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            elapsed = t0 - self._start_time
            did_work = False

            try:
                # 1. Independently track tabla strokes & taal position (never blocks singer!)
                if not self.capture.singer_only:
                    tabla_chunk, _, _ = self.capture.tabla_buffer.read_all()
                    if tabla_chunk.size > 0:
                        did_work = True
                    self.session.process_tabla_chunk(tabla_chunk, elapsed_s=elapsed)

                # 2. Continuously process singer mic -> pitch -> LiveAccompanist -> harmonium
                singer_chunk, singer_ts, _ = self.capture.singer_buffer.read_all()
                if singer_chunk.size > 0:
                    did_work = True
                    rows = self.session.process_singer_chunk(
                        singer_chunk,
                        capture_timestamp=singer_ts,
                        tabla_enabled=(not self.capture.singer_only),
                    )
                    snap = self.session.snapshot(elapsed)
                    if self._record_callback is not None and rows:
                        self._record_callback(elapsed, snap, rows)
                else:
                    snap = self.session.snapshot(elapsed)

                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._latest_snapshot = snap
                    if did_work:
                        self._iterations += 1
                        self._loop_sum_ms += dt_ms
                        if dt_ms > self._loop_max_ms:
                            self._loop_max_ms = dt_ms
                        self._loop_times_ms.append(dt_ms)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"

            # Sleep only the tiny remaining poll slice so worker stays crisp & low-CPU
            if not did_work:
                self._stop_event.wait(self.poll_interval_s)

    def start(self, start_hardware: bool = True) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._start_time = time.perf_counter()
        with self._lock:
            self._iterations = 0
            self._loop_sum_ms = 0.0
            self._loop_max_ms = 0.0
            self._loop_times_ms.clear()
            self._last_error = None

        if start_hardware:
            self.capture.start()
            if self.harmonium_output is not None:
                self.harmonium_output.start()

        self._thread = threading.Thread(
            target=self._run_loop,
            name="harmonium-dsp-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self, stop_hardware: bool = True) -> float:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if stop_hardware:
            if self.harmonium_output is not None:
                self.harmonium_output.stop()
            self.capture.stop()
        return self.elapsed_s
