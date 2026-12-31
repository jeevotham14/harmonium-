# AI Hindustani Classical Harmonium Accompanist

A real-time AI accompaniment system designed to listen simultaneously to a Hindustani classical **vocalist** (microphone 1) and a **tabla player** (microphone 2), understand continuous melodic movement (*meend, kan, gamak, andolan*), raga grammar, and taal cycles, and respond via a digital harmonium synthesizer.

> **Current Status: Phases 1, 2 & 3 Complete** — Dual audio capture, real-time continuous vocal F0 estimation, confidence scoring, independent tabla input-level monitoring, automatic tonic (`Sa`) detection, continuous Hindustani swara/saptak mapping, ornament-preserving pitch trajectory smoothing, real-time ornament recognition (`meend`, `kan`, `gamak`, `andolan`, `vibrato`), live ASCII contour, offline WAV/MP3 replay, and Matplotlib trajectory plotting.
>
> Phases 4–10 (digital harmonium synthesizer, phrase/pause detection, raga-aware improvisation, tabla/taal tracking, tihai generation, mukhda recognition, Streamlit dashboard) are intentionally scaffolded only and **not yet implemented**.

---

## Project Structure

```text
AI-Hindustani-Accompanist/
├── main.py                       # Phases 1-3 CLI (--list-devices, --benchmark, --singer-wav, --plot-trajectory)
├── requirements.txt              # Runtime dependencies
├── config/
│   ├── settings.py               # Typed YAML config loader (Audio, Pitch, Music, Trajectory, Tabla, Monitor)
│   └── default_config.yaml       # Tunable defaults
├── audio/
│   ├── devices.py                # PortAudio device discovery & resolution
│   ├── ring_buffer.py            # Lock-free SPSC float32 ring buffer with overrun tracking
│   ├── capture.py                # Non-blocking DualAudioCapture (separate, shared stereo, singer-only)
│   ├── level_meter.py            # RMS, peak dBFS, peak-hold, clipping, noise floor, spike indicator
│   └── replay.py                 # Offline .wav/.flac/.mp3/.m4a replay through the real-time pipeline
├── pitch/
│   ├── base.py                   # PitchDetector interface & PitchEstimate dataclass
│   ├── yin_detector.py           # Exact FFT-accelerated YIN continuous F0 estimator
│   ├── pipeline.py               # Sliding-window pitch pipeline & latency telemetry
│   └── trajectory.py             # Median despike + One-Euro adaptive smoother + rolling buffer + ASCII plot
├── music/
│   ├── swara.py                  # Continuous SwaraMapper (just/equal), saptak labels, tonic parser
│   ├── tonic_detector.py         # Streaming Sa/Pa/Ma harmonic-template tonic detector with manual override
│   └── ornaments.py              # Streaming meend, kan (e.g. Sa->(Ga)->Re), gamak, andolan, vibrato detector
├── rhythm/
│   └── tabla_monitor.py          # Phase 1: independent tabla mic level monitoring (Phase 7: taal tracking)
├── dashboard/
│   ├── cli_monitor.py            # Live Rich terminal UI with real-time pitch contour & ornaments
│   └── trajectory_plot.py        # Annotated Matplotlib PNG trajectory exporter
├── tests/                        # Pytest suite (68 tests)
├── raga/ harmonium/ accompaniment/ tihai/ models/ recordings/  # Reserved for later phases / local logs
```

---

## Installation

```powershell
cd "c:\Users\HP-VICTUS\OneDrive\Desktop\music\AI-Hindustani-Accompanist"
python -m pip install -r requirements.txt
# Optional for offline replay & trajectory plotting:
python -m pip install soundfile librosa matplotlib
```

---

## Usage

### Live Monitoring (Phases 1–3)
```powershell
python main.py                                          # Default dual-channel mic array
python main.py --silence-rms 0.0015                     # More sensitive gate for quiet laptop mics
python main.py --tonic C#3 --tuning just                # Manual Sa override
python main.py --singer-device 1 --tabla-device 2 --singer-channel 0 --tabla-channel 0
python main.py --singer-only --record-csv recordings/live.csv --plot-trajectory recordings/live.png
```

### Offline Replay (No Microphone Needed!)
Drop any vocal recording (`.wav`, `.flac`, `.mp3`, `.m4a` — even from your phone!) into `recordings/` and run:
```powershell
python main.py --singer-wav recordings/my_singing.wav --plot-trajectory recordings/my_plot.png
python main.py --singer-wav recordings/my_singing.wav --tonic 240 --record-csv recordings/my_log.csv
```

### Diagnostics & Tests
```powershell
python main.py --list-devices
python main.py --benchmark
python -m pytest -v
```

---

## Phase 3 Details (Trajectory & Ornaments)

- **Ornament-safe smoothing (`pitch/trajectory.py`):**
  - 3-point causal median despike suppresses isolated 1-frame YIN octave glitches without touching genuine ornaments lasting ≥ 2 frames.
  - Velocity-adaptive **One-Euro filter** in cents space smooths micro-jitter on sustained notes (`min_cutoff_hz = 4.0`) and opens up dynamically (`beta = 0.015`) during fast glides, kan swaras, gamaks, and taans.
  - **Raw `f0_hz` and `raw_cents_from_sa` are always preserved** alongside smoothed values.
- **Ornament recognition (`music/ornaments.py`):**
  - **Meend:** smooth directional glide (`>= 100 ms`, `>= 85¢`, monotonicity `>= 0.78`), emitted once settled at destination, recording all intermediate `passed_swaras`.
  - **Kan swara / intermediate touch:** brief grace-note excursion (`>= 70¢` up, `>= 55¢` return, `15–180 ms` dwell) such as **`Sa → (Ga) → Re`**, landing cleanly on the settled destination swara.
  - **Gamak:** rapid, deep oscillation (`3.2–10.5 Hz`, `>= 100¢` p2p).
  - **Andolan:** slow, gentle oscillation (`0.7–3.2 Hz`, `25–130¢` p2p).
  - **Vibrato:** fast, shallow modulation (`3.6–9.0 Hz`, `15–100¢` p2p).

---

## Known Limitations

- Phase 3 ornament unit tests use **synthetic vocal-like WAV fixtures** (harmonic rolloff + breath noise + smooth envelopes) for deterministic verification, not a labeled corpus of human Hindustani classical recordings. Real-world recordings with heavy reverb, tanpura bleed, or overlapping rapid ornaments should be validated using `--singer-wav --plot-trajectory`.
- On Windows AMD Microphone Arrays, built-in voice noise suppression can gate quiet singing to `-96 dBFS`; disable Audio Enhancements in Windows Sound Settings or use `--silence-rms 0.0015`.
