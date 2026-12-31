"""Rhythm subsystem: independent tabla monitoring, stroke detection, and taal tracking.

Phase 1: Input-level monitoring (`TablaInputMonitor`).
Phase 7: Real-time stroke detection (`TablaStrokeDetector`), taal definitions
         (`TAALS`, `get_taal`), and adaptive Teentaal tempo/Sam/Tali/Khali tracking (`TaalTracker`).
"""

from .stroke_detector import StrokeKind, TablaStroke, TablaStrokeDetector
from .taal import TAALS, TaalDefinition, get_taal
from .taal_tracker import TaalState, TaalTracker
from .tabla_monitor import TablaInputMonitor, TablaMonitorSnapshot

__all__ = [
    "StrokeKind",
    "TAALS",
    "TaalDefinition",
    "TaalState",
    "TaalTracker",
    "TablaInputMonitor",
    "TablaMonitorSnapshot",
    "TablaStroke",
    "TablaStrokeDetector",
    "get_taal",
]
