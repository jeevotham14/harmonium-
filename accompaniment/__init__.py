"""Phase 5+: Vocal phrase detection, pause recognition, and performance-state controller."""

from .phrase_detector import (
    HarmoniumRole,
    PauseKind,
    PhraseDetectorState,
    VocalPhrase,
    VocalPhraseDetector,
    VocalistState,
)
from .state_controller import (
    PerformanceSnapshot,
    PerformanceState,
    PerformanceStateController,
    StateTransition,
)

__all__ = [
    "HarmoniumRole",
    "PauseKind",
    "PerformanceSnapshot",
    "PerformanceState",
    "PerformanceStateController",
    "PhraseDetectorState",
    "StateTransition",
    "VocalPhrase",
    "VocalPhraseDetector",
    "VocalistState",
]
