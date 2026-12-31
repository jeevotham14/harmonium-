# AI Hindustani Classical Harmonium Accompanist

A real-time AI accompaniment system designed to listen simultaneously to a Hindustani classical **vocalist** (microphone 1) and a **tabla player** (microphone 2), understand continuous melodic movement (meend, kan, gamak, andolan), raga grammar, and taal cycles, and respond via a digital harmonium synthesizer.

> **Current Status: Phases 1 & 2 Complete** — Dual audio capture, real-time continuous vocal F0 estimation, confidence scoring, independent tabla input-level monitoring, automatic tonic (`Sa`) detection, continuous Hindustani swara/saptak mapping, live CLI monitor, and unit tests.
>
> Phases 3–10 (ornament/trajectory extraction, digital harmonium synthesizer, phrase/pause detection, raga-aware improvisation, tabla/taal tracking, tihai generation, mukhda recognition, Streamlit dashboard) are intentionally scaffolded only and **not yet implemented**.

---

## Project Structure

```text
AI-Hindustani-Accompanist/
├── main.py                       # Phase 1 & 2 CLI entry point (--list-devices, --benchmark, --tonic, live monitor)
├── requirements.txt              # Runtime dependencies
├── config/
│   ├── settings.py               # Typed YAML config loader & validator (Audio, Pitch, Music, Tabla, Monitor)
│   └── default_config.yaml       # Tunable audio, YIN, tonic/swara, tabla level, and monitor defaults
├── audio/
│   ├── devices.py                # PortAudio device discovery & resolution
│   ├── ring_buffer.py            # Lock-free SPSC float32 ring buffer with overrun tracking
│   ├── capture.py                # Non-blocking DualAudioCapture (separate, shared stereo, singer-only)
│   └── level_meter.py            # RMS, peak dBFS, peak-hold, clipping, noise floor, spike indicator
├── pitch/
│   ├── base.py                   # PitchDetector interface & PitchEstimate dataclass
│   ├── yin_detector.py           # Exact FFT-accelerated YIN continuous F0 estimator
│   └── pipeline.py               # Sliding-window pitch pipeline & latency telemetry
├── music/                        # Phase 2: Automatic tonic (Sa) & Hindustani swara mapping
│   ├── swara.py                  # SwaraMapper (just/equal), saptak labels, continuous cent deviation, tonic parser
│   └── tonic_detector.py         # Streaming Sa/Pa/Ma harmonic-template tonic detector with manual override & lock
├── rhythm/
│   └── tabla_monitor.py          # Phase 1: independent tabla mic level monitoring (Phase 7: taal tracking)
├── dashboard/
│   └── cli_monitor.py            # Live Rich terminal UI (runs outside audio callbacks)
├── tests/                        # Pytest suite (Phase 1 & 2: 43 tests)
├── raga/                         # Reserved (Phase 6: raga grammar)
├── harmonium/                    # Reserved (Phase 4: digital harmonium synthesizer)
├── accompaniment/                # Reserved (Phases 5-6 & 9: phrase/pause & mukhda return)
├── tihai/                        # Reserved (Phase 8: tihai generation & Sam sync)
├── models/                       # Reserved for trained ML checkpoints
└── recordings/                   # Reserved for validation WAV/CSV logs
```

---

## Hardware Requirements

- **Minimum (Phases 1–2):** Any modern CPU (no GPU required), Python 3.10+, and either a built-in stereo microphone array (`shared` mode: ch 0 = singer, ch 1 = tabla) or one USB microphone (`--singer-only`).
- **Recommended (live rehearsal with singer + tabla):** A 2+ channel USB audio interface (e.g., Focusrite Scarlett 2i2 / Zoom U-24 / Behringer UMC202HD) with two dynamic or condenser mics to eliminate inter-device clock drift. Two separate USB mics are also supported (`separate` mode).
- **Acoustic separation:** Position the vocal mic close to the vocalist and angle the tabla mic away from the vocalist/harmonium.

---

## Installation

```powershell
cd "c:\Users\HP-VICTUS\OneDrive\Desktop\music\AI-Hindustani-Accompanist"
python -m pip install -r requirements.txt
```

---

## Usage

### 1. List available audio devices
```powershell
python main.py --list-devices
```

### 2. Run the synthetic YIN accuracy & latency benchmark
```powershell
python main.py --benchmark
```

### 3. Run the live monitor (auto tonic detection + continuous swara mapping)

```powershell
# Auto-detect Sa from singing (uses default 2-ch stereo array in shared mode)
python main.py

# Manual tonic override (Hz or note name) + tuning system
python main.py --tonic C#3 --tuning just
python main.py --tonic 240 --tuning equal

# Two separate microphones (replace IDs from --list-devices)
python main.py --singer-device 1 --tabla-device 2 --singer-channel 0 --tabla-channel 0

# Single 2+ channel audio interface
python main.py --singer-device 1 --tabla-device 1 --singer-channel 0 --tabla-channel 1

# Single microphone only + CSV log (now includes sa_hz, swara, saptak, cents_from_sa, deviation_cents)
python main.py --singer-only --duration 30 --record-csv recordings/vocal_test.csv

# Plain text output (no Rich UI)
python main.py --plain
```

### 4. Run the unit test suite
```powershell
python -m pytest -v
```

---

## How Phase 2 Works (Tonic Detection & Swara Mapping)

- **Automatic Tonic (`music/tonic_detector.py`):**
  - Collects high-confidence voiced F0 observations over a rolling window (default `20 s`).
  - Weights each frame by pitch confidence and **melodic stability** so sustained nyasa notes outweigh fleeting glides/taans.
  - Builds a 1-cent resolution circular pitch-class histogram smoothed with a periodic Gaussian kernel (`sigma = 12¢`).
  - Scores candidates with a raga-agnostic **Sa + Pa (`+702¢`, weight `0.65`) + Ma (`+498¢`, weight `0.20`)** harmonic template:
    - Single sustained Sa resolves cleanly to Sa (not Ma or Pa).
    - Balanced Sa + Pa phrases resolve to Sa rather than flipping to Pa (avoiding the classic fifth error).
  - Resolves the Madhya Sa octave using the median (narrow span) or 30th percentile (full ragic span) of voiced F0s.
  - Reports top-3 candidate tonics, source (`calibrating`, `auto`, `locked`, `manual`), and supports `set_manual_tonic()` / `lock()` / `unlock()`.
- **Continuous Swara Mapping (`music/swara.py`):**
  - Supports **Just Intonation** (default: 1/1, 16/15, 9/8, 6/5, 5/4, 4/3, 45/32, 3/2, 8/5, 5/3, 9/5, 15/8) and **12-TET Equal Temperament** (`--tuning equal`).
  - Preserves exact `f0_hz`, continuous `cents_from_sa`, and signed `deviation_cents` (never quantizes away meend/andolan/shruti nuance).
  - Correctly handles octave wrap boundaries (e.g., `1190¢` above Sa maps to **Taar Sa `S'`, `-10¢`** rather than Madhya Sa).

---

## Validating Phases 1 & 2 With an Actual Singer

1. Start `python main.py --record-csv recordings/singer_check.csv` (or `--singer-only` with one mic).
2. **Silence (5 s):** Confirm `UNVOICED`, `0.0%` confidence, tonic stays `CALIBRATING`.
3. **Sustained Sa (5 s):** Confirm `Sa` locks within `~10–15¢` of the singer's drone/tanpura and `Swara Estimate` shows `S` near `0¢`.
4. **Alap with Sa & Pa:** Confirm `Sa` does **not** flip to `Pa`. Compare `Other candidates` in the display.
5. **Slow sargam (`Sa Re Ga Ma Pa Dha Ni Sa'`):** Verify correct swara labels and saptak markers (`.P`, `S`, `S'`) with no octave-drop glitches.
6. **Meend & andolan (`Sa → Ga → Re`):** Confirm `F0` and `cents_from_sa` vary continuously and the cent deviation gauge tracks movement smoothly.
7. **Manual override check:** Re-run with `--tonic <singer_sa>` (e.g., `--tonic C#3` or `--tonic 240`) and verify `MANUAL` mode and swara accuracy across registers.
8. **Tabla check:** Tap near the tabla mic during vocal silence and confirm `ACTIVE` / spike increments. Verify `PA_ovr=0` and `buf_ovr=0` in the session summary.

---

## Known Limitations

- Real-world Hindustani vocal recordings with room reverb, tanpura bleed, and fast gamak/taans have not yet been benchmarked; a real tanpura drone playing Sa+Pa simultaneously could bias mic pickup toward the drone if the vocal mic isn't positioned close to the singer.
- Phase 2 tonic detection is raga-agnostic (`Sa+Pa+Ma`); ragas that omit Pa (e.g., Malkauns, Marwa, Bageshri) still rely on Sa's resting weight and Ma/melodic anchor, and should be validated with real singers (manual `--tonic` override is always available).
- Measured baseline hardware latency on this machine (`44100 Hz`, `frame=2048`, `block=256`): PortAudio input `17.4 ms` + window group delay `23.2 ms` + DSP `< 0.5 ms` (~`41 ms` capture-to-F0).
