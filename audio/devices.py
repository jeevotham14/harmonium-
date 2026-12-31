"""Audio device discovery and resolution for separate mics and multichannel interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

try:
    import sounddevice as sd
except Exception as exc:  # pragma: no cover - import guard for headless environments
    sd = None  # type: ignore[assignment]
    _SD_IMPORT_ERROR: Optional[Exception] = exc
else:
    _SD_IMPORT_ERROR = None

DeviceRef = Optional[Union[int, str]]


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_default_input: bool
    is_default_output: bool


def _require_sounddevice():
    if sd is None:
        raise RuntimeError(
            "sounddevice is not available. Install it with: pip install sounddevice"
        ) from _SD_IMPORT_ERROR
    return sd


def list_devices(input_only: bool = False) -> list[AudioDeviceInfo]:
    """Query PortAudio devices and return structured metadata."""
    mod = _require_sounddevice()
    devices = mod.query_devices()
    hostapis = mod.query_hostapis()
    default_in, default_out = mod.default.device

    result: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev["max_input_channels"])
        if input_only and max_in <= 0:
            continue
        host_idx = int(dev["hostapi"])
        host_name = hostapis[host_idx]["name"] if 0 <= host_idx < len(hostapis) else "Unknown"
        result.append(
            AudioDeviceInfo(
                index=idx,
                name=str(dev["name"]),
                hostapi=str(host_name),
                max_input_channels=max_in,
                max_output_channels=int(dev["max_output_channels"]),
                default_samplerate=float(dev["default_samplerate"]),
                is_default_input=(idx == default_in),
                is_default_output=(idx == default_out),
            )
        )
    return result


def resolve_input_device(ref: DeviceRef) -> AudioDeviceInfo:
    """Resolve None, integer index, or case-insensitive name substring to an input device."""
    mod = _require_sounddevice()
    devices = list_devices(input_only=False)

    if ref is None:
        default_in = mod.default.device[0]
        if default_in is None or default_in < 0:
            raise RuntimeError("No default input audio device found on this system.")
        info = devices[int(default_in)]
        if info.max_input_channels <= 0:
            raise RuntimeError(f"Default device [{info.index}] {info.name!r} has no input channels.")
        return info

    if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
        idx = int(ref)
        if idx < 0 or idx >= len(devices):
            raise ValueError(f"Audio device index {idx} out of range (0..{len(devices) - 1}).")
        info = devices[idx]
        if info.max_input_channels <= 0:
            raise ValueError(
                f"Device [{idx}] {info.name!r} has 0 input channels (output-only)."
            )
        return info

    needle = ref.strip().lower()
    if not needle:
        return resolve_input_device(None)

    matches = [d for d in devices if d.max_input_channels > 0 and needle in d.name.lower()]
    if not matches:
        available = ", ".join(f"[{d.index}] {d.name}" for d in devices if d.max_input_channels > 0)
        raise ValueError(
            f"No input device matching {ref!r}. Available input devices: {available or 'none'}"
        )
    # Prefer default input if among matches, otherwise first match
    for m in matches:
        if m.is_default_input:
            return m
    return matches[0]


def format_device_table(devices: list[AudioDeviceInfo]) -> str:
    """Format audio devices into a readable text table."""
    lines = [
        f"{'ID':>3}  {'Def':<4} {'In':>3} {'Out':>3}  {'Rate':>7}  {'Host API':<20} Name",
        "-" * 88,
    ]
    for d in devices:
        flags = ("I" if d.is_default_input else " ") + ("O" if d.is_default_output else " ")
        lines.append(
            f"{d.index:>3}  {flags:<4} {d.max_input_channels:>3} {d.max_output_channels:>3}  "
            f"{int(d.default_samplerate):>7}  {d.hostapi:<20.20} {d.name}"
        )
    return "\n".join(lines)
