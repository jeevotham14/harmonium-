"""Rhythm subsystem: independent tabla monitoring, stroke detection, and taal tracking.

Phase 1: Input-level monitoring (`TablaInputMonitor`).
Phase 7: Real-time stroke detection (`TablaStrokeDetector`), taal definitions
         (`TAALS`, `get_taal`), and adaptive Teentaal tempo/Sam/Tali/Khali tracking (`TaalTracker`).
"""

from .stroke_detector import StrokeKind, TablaStroke, TablaStrokeDetector
from .taal import (
    ALL_LAYAKARI,
    TAALS,
    TaalDefinition,
    add_or_update_taal,
    get_taal,
    load_custom_taals,
    save_custom_taal,
    search_taals,
)
from .taal_tracker import TaalState, TaalTracker
from .tabla_monitor import TablaInputMonitor, TablaMonitorSnapshot

__all__ = [
    "ALL_LAYAKARI",
    "StrokeKind",
    "TAALS",
    "TaalDefinition",
    "TaalState",
    "TaalTracker",
    "TablaInputMonitor",
    "TablaMonitorSnapshot",
    "TablaStroke",
    "TablaStrokeDetector",
    "add_or_update_taal",
    "get_taal",
    "load_custom_taals",
    "save_custom_taal",
    "search_taals",
]
