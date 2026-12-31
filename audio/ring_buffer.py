"""Lock-free single-producer single-consumer (SPSC) audio ring buffer.

Designed for real-time audio callbacks:
- Producer (`write`) allocates zero heap memory, acquires zero locks, and raises
  no exceptions. It only mutates the buffer backing array and `write_pos` /
  `last_write_time`.
- Consumer (`read` / `read_latest`) only mutates `read_pos` and overrun counters.
  When the consumer falls behind by more than `capacity` samples, it jumps
  forward to keep the *most recent* audio so real-time latency cannot grow
  unboundedly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RingBufferStats:
    capacity: int
    available: int
    total_written: int
    total_read: int
    overrun_count: int
    dropped_samples: int
    last_write_time: float


class SPSCRingBuffer:
    """Wait-free float32 mono ring buffer for SPSC audio transfer."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"Ring buffer capacity must be positive, got {capacity}")
        self._capacity = int(capacity)
        self._buf = np.zeros(self._capacity, dtype=np.float32)
        self._write_pos = 0
        self._read_pos = 0
        self._last_write_time = 0.0
        self._overrun_count = 0
        self._dropped_samples = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def available(self) -> int:
        diff = self._write_pos - self._read_pos
        if diff < 0:
            return 0
        return diff if diff <= self._capacity else self._capacity

    def reset(self) -> None:
        """Reset buffer indices and counters (call only while stream is stopped)."""
        self._buf.fill(0.0)
        self._write_pos = 0
        self._read_pos = 0
        self._last_write_time = 0.0
        self._overrun_count = 0
        self._dropped_samples = 0

    def write(self, samples: np.ndarray, timestamp: float | None = None) -> int:
        """Append mono float32 samples from the audio callback thread.

        If `len(samples) > capacity`, only the newest `capacity` samples are written.
        Never raises or blocks.
        """
        n = samples.shape[0]
        if n == 0:
            return 0

        if n >= self._capacity:
            samples = samples[-self._capacity :]
            n = self._capacity

        write_idx = self._write_pos % self._capacity
        first = self._capacity - write_idx
        if n <= first:
            self._buf[write_idx : write_idx + n] = samples
        else:
            self._buf[write_idx:] = samples[:first]
            self._buf[: n - first] = samples[first:]

        # Publish timestamp before advancing write_pos (GIL-ordered in CPython)
        self._last_write_time = time.perf_counter() if timestamp is None else timestamp
        self._write_pos += n
        return n

    def _sync_overrun(self) -> int:
        """If producer lapped consumer, skip oldest samples and record overrun."""
        write_pos = self._write_pos
        unread = write_pos - self._read_pos
        if unread > self._capacity:
            dropped = unread - self._capacity
            self._read_pos = write_pos - self._capacity
            self._overrun_count += 1
            self._dropped_samples += dropped
        return write_pos

    def read(self, count: int) -> tuple[np.ndarray, float, int]:
        """Read up to `count` oldest unread samples.

        Returns `(data, last_write_time, dropped_in_call)`.
        If fewer than `count` samples are available, returns whatever is available
        (possibly empty array).
        """
        if count <= 0:
            return np.empty(0, dtype=np.float32), self._last_write_time, 0

        prev_dropped = self._dropped_samples
        write_pos = self._sync_overrun()
        dropped_now = self._dropped_samples - prev_dropped

        avail = write_pos - self._read_pos
        if avail <= 0:
            return np.empty(0, dtype=np.float32), self._last_write_time, dropped_now

        to_read = count if count < avail else avail
        read_idx = self._read_pos % self._capacity
        out = np.empty(to_read, dtype=np.float32)

        first = self._capacity - read_idx
        if to_read <= first:
            out[:] = self._buf[read_idx : read_idx + to_read]
        else:
            out[:first] = self._buf[read_idx:]
            out[first:] = self._buf[: to_read - first]

        ts = self._last_write_time
        self._read_pos += to_read
        return out, ts, dropped_now

    def read_all(self) -> tuple[np.ndarray, float, int]:
        """Drain all currently available samples (up to capacity)."""
        return self.read(self._capacity)

    def stats(self) -> RingBufferStats:
        write_pos = self._write_pos
        unread = write_pos - self._read_pos
        available = unread if 0 <= unread <= self._capacity else self._capacity
        return RingBufferStats(
            capacity=self._capacity,
            available=available,
            total_written=write_pos,
            total_read=self._read_pos,
            overrun_count=self._overrun_count,
            dropped_samples=self._dropped_samples,
            last_write_time=self._last_write_time,
        )
