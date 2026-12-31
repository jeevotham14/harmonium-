"""Tests for the lock-free SPSC audio ring buffer."""

from __future__ import annotations

import numpy as np
import pytest

from audio.ring_buffer import SPSCRingBuffer


def test_fifo_wrap_around() -> None:
    buf = SPSCRingBuffer(capacity=10)
    a = np.arange(6, dtype=np.float32)
    b = np.arange(6, 13, dtype=np.float32)

    assert buf.write(a, timestamp=1.0) == 6
    out1, ts1, dropped1 = buf.read(4)
    np.testing.assert_array_equal(out1, a[:4])
    assert ts1 == 1.0
    assert dropped1 == 0
    assert buf.available == 2

    # Causes wrap-around in backing storage
    assert buf.write(b, timestamp=2.0) == 7
    out2, ts2, dropped2 = buf.read_all()
    np.testing.assert_array_equal(out2, np.arange(4, 13, dtype=np.float32))
    assert ts2 == 2.0
    assert dropped2 == 0
    assert buf.available == 0


def test_overrun_skips_to_newest_samples() -> None:
    buf = SPSCRingBuffer(capacity=8)
    buf.write(np.arange(6, dtype=np.float32), timestamp=1.0)
    buf.write(np.arange(6, 14, dtype=np.float32), timestamp=2.0)  # 14 total written; 6 oldest overwritten

    out, ts, dropped = buf.read_all()
    assert dropped == 6
    assert ts == 2.0
    np.testing.assert_array_equal(out, np.arange(6, 14, dtype=np.float32))

    stats = buf.stats()
    assert stats.overrun_count == 1
    assert stats.dropped_samples == 6
    assert stats.total_written == 14


def test_oversized_write_keeps_latest_capacity() -> None:
    buf = SPSCRingBuffer(capacity=5)
    data = np.arange(12, dtype=np.float32)
    written = buf.write(data, timestamp=3.5)
    assert written == 5
    out, ts, dropped = buf.read_all()
    assert dropped == 0
    assert ts == 3.5
    np.testing.assert_array_equal(out, np.arange(7, 12, dtype=np.float32))


def test_empty_read_and_reset() -> None:
    buf = SPSCRingBuffer(capacity=8)
    out, _, dropped = buf.read(4)
    assert out.size == 0
    assert dropped == 0

    buf.write(np.ones(5, dtype=np.float32), timestamp=1.0)
    buf.reset()
    assert buf.available == 0
    assert buf.stats().total_written == 0
    assert buf.stats().overrun_count == 0


def test_invalid_capacity_raises() -> None:
    with pytest.raises(ValueError):
        SPSCRingBuffer(0)
    with pytest.raises(ValueError):
        SPSCRingBuffer(-4)
