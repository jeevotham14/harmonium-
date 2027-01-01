"""Optional PyTorch / TorchCREPE neural pitch tracker (CPU or NVIDIA CUDA).

Design rules:
- Loads the neural model **once** (lazy singleton) rather than per frame.
- Auto-detects CUDA when a CUDA-enabled PyTorch build is installed (e.g., HP Victus RTX 3050),
  and falls back cleanly to CPU otherwise.
- Never blocks the real-time audio callback (intended for worker thread or offline batch mode).
- If `torchcrepe` is not installed or neural inference fails, gracefully falls back to
  `YinPitchDetector` and reports `backend_status` transparently.
"""

from __future__ import annotations

import logging
import time
from math import gcd
from typing import Optional

import numpy as np
from scipy.signal import resample_poly

from audio.level_meter import linear_to_dbfs
from config.settings import PitchConfig
from .base import PitchDetector, PitchEstimate
from .yin_detector import YinPitchDetector

_log = logging.getLogger(__name__)


def detect_torch_device(preferred: str = "auto") -> str:
    """Return `'cuda'` when compatible GPU PyTorch is available, else `'cpu'`."""
    pref = preferred.strip().lower()
    if pref == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class CrepePitchTracker(PitchDetector):
    """Optional TorchCREPE wrapper with single-load caching and safe YIN fallback."""

    def __init__(
        self,
        sample_rate: int,
        config: PitchConfig,
        model_capacity: str = "tiny",
        device: str = "auto",
        batch_size: int = 1,
    ) -> None:
        config.validate(sample_rate)
        self.sample_rate = int(sample_rate)
        self.config = config
        self.model_capacity = model_capacity
        self.requested_device = device
        self.batch_size = int(max(1, batch_size))
        self.device = detect_torch_device(device)
        self._fallback = YinPitchDetector(sample_rate, config)
        self._torch = None
        self._torchcrepe = None
        self._available = False
        self._load_error: Optional[str] = None
        self._model_loaded = False

        self._try_load()

    @property
    def available(self) -> bool:
        return self._available

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def _try_load(self) -> None:
        try:
            import torch
            import torchcrepe

            self._torch = torch
            self._torchcrepe = torchcrepe
            self._available = True
            self._load_error = None
        except Exception as exc:
            self._available = False
            self._load_error = f"{type(exc).__name__}: {exc}"

    def _resample_to_16k(self, audio: np.ndarray) -> np.ndarray:
        target_sr = 16000
        if self.sample_rate == target_sr:
            return audio.astype(np.float32)
        g = gcd(self.sample_rate, target_sr)
        return resample_poly(audio, target_sr // g, self.sample_rate // g).astype(np.float32)

    def detect_batch(self, audio: np.ndarray, hop_length_16k: int = 160) -> tuple[np.ndarray, np.ndarray]:
        """Run batched TorchCREPE inference on a continuous mono waveform (offline/worker)."""
        if not self._available or self._torch is None or self._torchcrepe is None:
            raise RuntimeError(f"TorchCREPE unavailable: {self._load_error}")

        wav16 = self._resample_to_16k(audio)
        tensor = self._torch.tensor(wav16, dtype=self._torch.float32).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            f0, periodicity = self._torchcrepe.predict(
                tensor,
                16000,
                hop_length=hop_length_16k,
                fmin=float(self.config.fmin_hz),
                fmax=float(self.config.fmax_hz),
                model=self.model_capacity,
                batch_size=max(1, self.batch_size),
                device=self.device,
                return_periodicity=True,
            )
            self._model_loaded = True
        return f0.squeeze(0).cpu().numpy(), periodicity.squeeze(0).cpu().numpy()

    def detect(self, frame: np.ndarray, timestamp: float = 0.0) -> PitchEstimate:
        if not self._available or self._torch is None or self._torchcrepe is None:
            return self._fallback.detect(frame, timestamp=timestamp)

        t0 = time.perf_counter()
        arr = np.asarray(frame, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            return PitchEstimate(timestamp, 0.0, 0.0, 1.0, False, 0.0, -120.0, (time.perf_counter() - t0) * 1000.0)

        x = (arr - float(np.mean(arr))) if self.config.remove_dc else arr
        rms = float(np.sqrt(np.mean(x * x)))
        rms_dbfs = linear_to_dbfs(rms)
        if rms < self.config.silence_rms_threshold:
            return PitchEstimate(timestamp, 0.0, 0.0, 1.0, False, rms, rms_dbfs, (time.perf_counter() - t0) * 1000.0)

        try:
            f0_arr, conf_arr = self.detect_batch(x, hop_length_16k=max(64, int(16000 * (len(x) / self.sample_rate) / 2)))
            f0_hz = float(np.median(f0_arr)) if f0_arr.size else 0.0
            conf = float(np.median(conf_arr)) if conf_arr.size else 0.0
            in_range = self.config.fmin_hz <= f0_hz <= self.config.fmax_hz
            voiced = in_range and (conf >= self.config.min_confidence)
            return PitchEstimate(
                timestamp=timestamp,
                f0_hz=f0_hz if voiced else 0.0,
                confidence=float(np.clip(conf, 0.0, 1.0)),
                aperiodicity=float(np.clip(1.0 - conf, 0.0, 1.0)),
                voiced=voiced,
                rms=rms,
                rms_dbfs=rms_dbfs,
                dsp_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            _log.warning("TorchCREPE inference failed, falling back to YIN: %s", exc)
            return self._fallback.detect(frame, timestamp=timestamp)
