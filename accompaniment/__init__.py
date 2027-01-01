"""Phase 5+: Vocal phrase detection, pause recognition, and performance-state controller."""

from .phrase_detector import (
    HarmoniumRole,
    PauseKind,
    PhraseDetectorState,
    VocalPhrase,
    VocalPhraseDetector,
    VocalistState,
)
from .session import AccompanistSession, SessionSnapshot, create_harmonium_engine
from .state_controller import (
    PerformanceSnapshot,
    PerformanceState,
    PerformanceStateController,
    StateTransition,
)

__all__ = [
    "AccompanistSession",
    "HarmoniumRole",
    "PauseKind",
    "PerformanceSnapshot",
    "PerformanceState",
    "PerformanceStateController",
    "PhraseDetectorState",
    "SessionSnapshot",
    "StateTransition",
    "VocalPhrase",
    "VocalPhraseDetector",
    "VocalistState",
    "create_harmonium_engine",
]
