# AI Hindustani Classical Harmonium Accompanist

A real-time AI accompaniment system that listens simultaneously to a Hindustani classical **vocalist** (microphone 1) and a **tabla player** (microphone 2), tracks continuous melodic movement (*meend, kan, gamak, andolan*), raga grammar, and taal cycles, and accompanies via a real-sample / hybrid digital harmonium engine.

> **Status: Phases 1–10 Implemented & Automated Tests Passing (`303 passed`).**  
> See [docs/PHASE10_REPORT.md](docs/PHASE10_REPORT.md) for measured latency/CPU benchmarks, hardware probe results, and known limitations.

---

## Architecture (Phases 1–10)

```text
AI-Hindustani-Accompanist/
├── main.py                      # Unified CLI (live monitor, replay, demos, mukhda learning)
├── config/                      # Typed YAML configuration & defaults
├── audio/                       # Dual capture (separate/shared/singer-only), SPSC ring buffers, replay
├── pitch/                       # FFT-accelerated YIN F0 + One-Euro trajectory smoothing
├── music/                       # Auto Sa detection, continuous swara mapping, ornament recognizer
├── harmonium/                   # Vectorized real-sample player (E1–E4) + physics synth + follower
├── accompaniment/               # Phrase/pause detector, state controller & unified AccompanistSession
├── raga/                        # Yaman, Bhairav & Bhupali grammar, validator & phrase improviser
├── rhythm/                      # Tabla monitor, stroke detector & adaptive Teentaal/Sam tracker
├── tihai/                       # Exact mathematical Sam-synced tihai generator & scheduler
├── mukhda/                      # Mukhda learning/notation, DTW matcher, re-entry predictor & coordinator
├── dashboard/
│   ├── cli_monitor.py           # Live Rich terminal UI (Phases 1–9 telemetry)
│   ├── trajectory_plot.py       # Annotated Matplotlib pitch contour PNG exporter
│   └── app.py                   # Streamlit control dashboard (overrides, studio, analyzer, report)
├── docs/PHASE10_REPORT.md       # Measured Phase 10 integration & validation report
└── tests/                       # 303 automated unit & end-to-end integration tests
```

---

## Installation

```powershell
cd "c:\Users\HP-VICTUS\OneDrive\Desktop\music\AI-Hindustani-Accompanist"
python -m pip install -r requirements.txt
```

---

## Quick Start

### 1. Streamlit Control Dashboard
```powershell
streamlit run dashboard/app.py
```

### 2. Offline Audio Demos (Real Harmonium Samples, No Mic Needed)
```powershell
# Complete Phase 9 cycle: Mukhda -> Pause -> Improvisation -> Tihai -> Sam -> Resumed Mukhda
python main.py --render-full-flow-demo "recordings\phase9_full_flow_demo.wav" --raga yaman --bpm 110 --tonic G3

# Exact Sam-synchronized tihai with beat/Sam clicks
python main.py --render-tihai-demo "recordings\tihai_yaman_demo.wav" --raga yaman --bpm 110 --start-matra 7 --tonic G3

# Raga-aware harmonium improvisation (4 rule-validated phrases)
python main.py --render-raga-demo "recordings\yaman_improv_demo.wav" --raga yaman --tonic G3
```

### 3. Learn a Mukhda From Your Vocal Recording
```powershell
python main.py --learn-mukhda-wav "recordings\my_mukhda.wav" --raga yaman --bpm 110 --save-mukhda "models\my_mukhda.json"
```

### 4. Live Dual-Input Accompaniment (Use Headphones!)
```powershell
python main.py --list-devices
python main.py --raga yaman --tonic G3 --mukhda ".N R G R S" --play-harmonium
# With separate USB microphones:
python main.py --singer-device 1 --tabla-device 2 --tabla-channel 0 --play-harmonium
```

### 5. Run Tests & Benchmark
```powershell
python -m pytest -q
python main.py --benchmark
```

---

## Measured Performance Summary (This Machine, 44.1 kHz, Block=256 / 5.80 ms)

- **Automated tests:** `303 passed in 32.10s` (including full 10-phase dual-stream integration test)
- **DSP compute (`YIN`):** `avg=0.322 ms`, `p95=0.788 ms`, `max=1.096 ms`
- **Vectorized real harmonium render (`2 voices`):** `p50=0.254 ms`, `p95=0.283 ms`, `max=0.419 ms` (**2.65× faster** after Phase 10 optimization)
- **Live PortAudio probe:** `456` input callbacks (`0` overruns), `426` output callbacks (`0` underruns), `~40.9 ms` input→F0, `~145.6 ms` input→Windows MME speaker (dominated by `104.5 ms` MME driver buffer)

Full details and known limitations: [docs/PHASE10_REPORT.md](docs/PHASE10_REPORT.md).
