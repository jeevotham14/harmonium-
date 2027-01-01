"""Phase 5+: Vocal phrase detection, pause recognition, and performance-state controller."""

from .live_accompanist import (
    AccompanimentMode,
    LiveAccompanimentStatus,
    LiveAccompanist,
)
from .phrase_detector import (
    HarmoniumRole,
    PauseKind,
    PhraseDetectorState,
    VocalPhrase,
    VocalPhraseDetector,
    VocalistState,
)
from .realtime_runner import RealtimeAudioEngine, WorkerStats
from .session import AccompanistSession, SessionSnapshot, create_harmonium_engine
from .state_controller import (
    PerformanceSnapshot,
    PerformanceState,
    PerformanceStateController,
    StateTransition,
)

__all__ = [
    "AccompanimentMode",
    "AccompanistSession",
    "HarmoniumRole",
    "LiveAccompanimentStatus",
    "LiveAccompanist",
    "PauseKind",
    "PerformanceSnapshot",
    "PerformanceState",
    "PerformanceStateController",
    "PhraseDetectorState",
    "RealtimeAudioEngine",
    "SessionSnapshot",
    "StateTransition",
    "VocalPhrase",
    "VocalPhraseDetector",
    "VocalistState",
    "WorkerStats",
    "create_harmonium_engine",
]
