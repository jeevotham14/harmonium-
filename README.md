# AI Hindustani Classical Harmonium Accompanist

A real-time AI accompaniment system designed to listen simultaneously to a Hindustani classical **vocalist** (microphone 1) and a **tabla player** (microphone 2), understand continuous melodic movement (*meend, kan, gamak, andolan*), raga grammar, and taal cycles, and respond via a digital harmonium synthesizer.

> **Current Status: Phases 1–4 Complete** — Dual audio capture, real-time continuous vocal F0 estimation, confidence scoring, independent tabla input-level monitoring, automatic tonic (`Sa`) detection, continuous Hindustani swara/saptak mapping, ornament-preserving pitch trajectory smoothing, real-time ornament recognition (`meend`, `kan`, `gamak`, `andolan`, `vibrato`), offline WAV/MP3 replay, Matplotlib trajectory plotting, **and the hybrid digital harmonium synthesizer with live continuous vocal pitch following**.
>
> Phases 5–10 (phrase/pause detection, raga-aware improvisation, tabla/taal tracking, tihai generation, mukhda recognition, Streamlit dashboard) are intentionally scaffolded only and **not yet implemented**.

---

## Project Structure

```text
AI-Hindustani-Accompanist/
├── main.py                       # Phases 1-4 CLI (capture, replay, plots, demo WAV, live harmonium)
├── requirements.txt              # Runtime dependencies
├── config/
│   ├── settings.py               # Typed YAML config loader (Audio, Pitch, Music, Trajectory, Harmonium, Tabla, Monitor)
│   └── default_config.yaml       # Tunable defaults
├── audio/
│   ├── devices.py                # PortAudio device discovery & resolution
│   ├── ring_buffer.py            # Lock-free SPSC float32 ring buffer with overrun tracking
│   ├── capture.py                # Non-blocking DualAudioCapture (separate, shared stereo, singer-only)
│   ├── level_meter.py            # RMS, peak dBFS, peak-hold, clipping, noise floor, spike indicator
│   └── replay.py                 # Offline .wav/.flac/.mp3/.m4a replay through Phases 1-3 pipeline
├── pitch/
│   ├── base.py                   # PitchDetector interface & PitchEstimate dataclass
│   ├── yin_detector.py           # Exact FFT-accelerated YIN continuous F0 estimator
│   ├── pipeline.py               # Sliding-window pitch pipeline & latency telemetry
│   └── trajectory.py             # Median despike + One-Euro adaptive smoother + rolling buffer + ASCII plot
├── music/
│   ├── swara.py                  # Continuous SwaraMapper (just/equal), saptak labels, tonic parser
│   ├── tonic_detector.py         # Streaming Sa/Pa/Ma harmonic-template tonic detector with manual override
│   └── ornaments.py              # Streaming meend, kan (Sa->(Ga)->Re), gamak, andolan, vibrato detector
├── harmonium/                    # Phase 4: Hybrid Digital Harmonium Engine
│   ├── registers.py              # 6 registers/couplers (bass, male, female, coupled_bm, coupled_mf, coupled_all)
│   ├── synth.py                  # Free-reed additive + body formant EQ + bellows air + ADSR + continuous pitch + MIDI
│   ├── output.py                 # Non-blocking PortAudio OutputStream + render_demo_wav()
│   └── follower.py               # HarmoniumFollower bridging TrajectoryPoint -> HarmoniumEngine
├── rhythm/
│   └── tabla_monitor.py          # Phase 1: independent tabla mic level monitoring (Phase 7: taal tracking)
├── dashboard/
│   ├── cli_monitor.py            # Live Rich terminal UI (contour, ornaments, harmonium output status)
│   └── trajectory_plot.py        # Annotated Matplotlib PNG trajectory exporter
├── tests/                        # Pytest suite (74 tests)
└── raga/ accompaniment/ tihai/ models/ recordings/  # Reserved for later phases / local logs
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

### 1. Hear the Digital Harmonium Right Away (No Microphone Needed!)
```powershell
python main.py --render-harmonium-demo recordings/harmonium_demo.wav --harmonium-register coupled_bm --tonic 240
```
Renders a 7.6 s Hindustani phrase demonstrating sustained *Sa*, *meend* (`Sa → Pa`), *kan* (`Sa → (Ga) → Re`), *andolan* on *komal Ga*, and *gamak* returning to *Sa*.

### 2. Offline Vocal Replay → Harmonium Accompaniment WAV + Plot
```powershell
python main.py --singer-wav recordings/your_singing.wav --output-wav recordings/harmonium_out.wav --plot-trajectory recordings/trajectory.png
```

### 3. Live Vocal-Following Harmonium (Use Headphones to Avoid Feedback!)
```powershell
python main.py --play-harmonium --harmonium-register coupled_bm --harmonium-volume 0.55 --harmonium-timbre 0.55
python main.py --play-harmonium --silence-rms 0.0015 --tonic C#3
```

### 4. Tests & Diagnostics
```powershell
python -m pytest -v
python main.py --list-devices
python main.py --benchmark
```

---

## Phase 4 Harmonium Synthesis Architecture & Measured Performance

- **Hybrid synthesis (`harmonium/synth.py`):** Band-limited brass free-reed harmonic bank (18 partials, dynamically anti-aliased near Nyquist) + dual-reed detuning shimmer + 6 selectable octave couplers + stateful biquad wooden-body formant EQ + gated bellows air noise + soft `tanh` brass saturation + click-free ADSR + continuous per-sample phase accumulation and exponential pitch glide. No external SF2/soundfont download required.
- **Measured render latency (this machine, `44100 Hz`, `256` sample block, `5.80 ms` budget):**
  - `male` (2 reed ranks): `p50=0.557 ms`, `p95=0.776 ms`, `max=0.996 ms`
  - `coupled_bm` (3 reed ranks): `p50=0.674 ms`, `p95=1.355 ms`, `max=1.427 ms`
  - `coupled_all` (4 reed ranks): `p50=0.978 ms`, `p95=1.658 ms`, `max=1.861 ms`
- **Measured Windows MME output stream (`[3] Speaker (Realtek(R) Audio)`):** `81` callbacks, `0` underflows, PortAudio reported output latency **`104.5 ms`** (standard deep MME buffer on Windows; use headphones + a WASAPI/ASIO audio interface for low-latency live stage monitoring).

---

## Known Limitations

- The synthesizer is a physics-inspired hybrid additive/formant model (not multi-sampled from a physical Calcutta harmonium). An optional sample-layer path can be added in a future enhancement if desired.
- Windows MME speaker output adds ~`104 ms` of driver buffering; use headphones during live `--play-harmonium` testing to prevent speaker-to-mic feedback loops.
