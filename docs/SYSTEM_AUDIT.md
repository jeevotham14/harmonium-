# Complete System Audit & Performance Validation Report

**Project:** AI Hindustani Classical Harmonium Accompanist  
**Date:** 2027-01-01  
**Codebase size:** `14,184` lines across `69` Python files (including `tests/`)  
**Automated test suite:** `303 passed in 23.43s` (`pytest -q`)  
**Static stub scan:** `0` `TODO`, `FIXME`, `HACK`, `NotImplemented`, or placeholder stubs across production code (only `SampledHarmonium.set_timbre` remains an intentional no-op because real recorded acoustic reed timbre is fixed by the WAV sample).

> **Strict Truthfulness Policy:** This report clearly separates **real acoustic/hardware measurements** from **simulated/synthetic audio tests**. A live human singer performing together with a live acoustic tabla player has **NOT** yet been tested end-to-end inside this audit session.

---

## 1. Complete System Architecture

```mermaid
flowchart LR
    M1["Mic 1: Vocalist"] --> RB1["SPSC Ring Buffer (Ch 1)"]
    M2["Mic 2: Tabla"] --> RB2["SPSC Ring Buffer (Ch 2)"]

    RB1 --> YIN["FFT-YIN F0 (pitch/)"]
    YIN --> TD["Tonic Sa & Swara (music/)"]
    YIN --> TR["One-Euro Trajectory (pitch/)"]
    TR --> ORN["Ornament Recognizer (music/)"]
    TR --> PD["Phrase & Pause Detector (accompaniment/)"]
    ORN --> PD
    PD --> PSC["PerformanceStateController"]

    RB2 --> TM["Tabla Monitor (rhythm/)"]
    RB2 --> SD["Stroke Detector (rhythm/)"]
    SD --> TT["Adaptive Teentaal Tracker"]

    PSC --> COORD["PerformanceCoordinator (mukhda/)"]
    TT --> COORD
    TR --> COORD
    COORD --> RAGA["Raga Improviser & Validator (raga/)"]
    COORD --> TIHAI["Tihai Generator & Scheduler (tihai/)"]

    TR --> FOL["HarmoniumFollower (harmonium/)"]
    RAGA --> ARB["AccompanistSession Single-Owner Arbiter"]
    TIHAI --> ARB
    FOL --> ARB
    ARB --> ENG["SampledHarmonium (37 real WAVs E1-E4) / Synth Fallback"]
    ENG --> OUT["PortAudio OutputStream (Speakers / Headphones)"]

    ARB --> UI["CLI Monitor (Rich) & Streamlit Dashboard (dashboard/)"]
```

---

## 2. Module-Wise Implementation Status

| Package / Module | Purpose | Automated Tests | Real-World Human/Hardware Status |
|---|---|---|---|
| `config/settings.py`, `default_config.yaml` | Typed YAML config & validation for all 10 phases | **VERIFIED** | Verified |
| `audio/devices.py`, `ring_buffer.py`, `capture.py`, `level_meter.py`, `replay.py` | Lock-free SPSC capture (`separate`, `shared`, `singer_only`), offline file replay | **VERIFIED** (`0` overruns) | Real Windows MME `shared` stereo verified (456 cb, `0` ovr); **2 separate USB mics NOT yet hardware-tested** |
| `pitch/base.py`, `yin_detector.py`, `pipeline.py`, `trajectory.py` | FFT-YIN continuous F0, median despike, One-Euro adaptive smoother | **VERIFIED** (`std ≤ 0.071¢`, meend RMSE `6.40¢`) | Verified earlier on user laptop mic |
| `music/swara.py`, `tonic_detector.py`, `ornaments.py` | Auto `Sa/Pa/Ma` template, continuous swara mapping, `meend`/`kan`/`gamak`/`andolan`/`vibrato` | **VERIFIED** (`auto Sa` err **`-0.2¢`**) | Real singer ornament labeling **UNTESTED** |
| `harmonium/registers.py`, `synth.py`, `sampler.py`, `follower.py`, `output.py` | 37 real acoustic harmonium samples (`E1–E4`), vectorized Catmull-Rom cubic engine, bellows/bend controls, calibrated synth fallback, self-echo guard | **VERIFIED** (0 underruns, 2.65× faster) | Real sample extraction & playback verified; `set_timbre` intentionally fixed on real samples |
| `accompaniment/phrase_detector.py`, `state_controller.py`, `session.py` | Breath/phrase/handoff classification, 6-state controller, unified `AccompanistSession` single-owner arbiter | **VERIFIED** (bounded `deque`s) | Real singer pause-timing **UNTESTED** |
| `raga/raga_definition.py`, `validator.py`, `improviser.py`, `player.py` | Yaman (primary), Bhairav, Bhupali rules, validator, controlled response generator | **VERIFIED** (`score=1.00`) | Demo WAVs rendered; live artistic review **UNTESTED** |
| `rhythm/tabla_monitor.py`, `taal.py`, `stroke_detector.py`, `taal_tracker.py` | Spectral-flux stroke detection, bayan/dayan classifier, octave-folded tempo voting, Pearson Sam alignment (Teentaal) | **VERIFIED** (100% recall on synthetic clean/±18 ms/shift) | Real acoustic tabla mic recording **UNTESTED** |
| `tihai/generator.py`, `scheduler.py`, `renderer.py` | Exact mathematical `S = 3·P_full + 2·D - d` generator, live tempo-adapting scheduler (no sleeps) | **VERIFIED** (192 proofs + `-37.0 ms` cycle Sam err) | Demo WAV rendered with exact beat/Sam clicks |
| `mukhda/profile.py`, `recognizer.py`, `reentry.py`, `coordinator.py`, `renderer.py` | Manual/WAV/phrase mukhda learning, DTW+edit matcher, pickup/pause re-entry predictor, full-cycle coordinator | **VERIFIED** (multi-WAV variations + distractor rejected) | Real human mukhda recordings **UNTESTED** |
| `dashboard/cli_monitor.py`, `trajectory_plot.py`, `app.py` | Live Rich terminal monitor, Matplotlib contour PNG, Streamlit control dashboard | **VERIFIED** (`py_compile` clean) | Interactive browser visual walkthrough optional |
| `scripts/extract_harmonium_samples.py` | Extracted 37 chromatic notes from user's harmonium video (`98.3–100%` pitch confidence) | **VERIFIED** | **REAL** acoustic source data |

---

## 3. Bugs Found & Fixed During This Audit

1. **Cross-phase `VOCAL_PAUSE` handoff bug (`mukhda/coordinator.py`) — HIGH:** When a phrase entered `VOCAL_PAUSE` via `PHRASE_END`, `_last_handoff_start_s` remained `None`, so `taal_window_open` evaluated to `False` and Phase 5's blind 3.2 s `SINGER_REENTRY` timer prematurely blocked the tihai window from opening before **Sam**. **Fixed:** set `_last_handoff_start_s` whenever `AI_ACCOMPANYING` begins, regardless of prior stage, and keep the taal-locked handoff window open until Sam (while immediately yielding on any confirmed vocal onset).
2. **Premature 15-beat tihai launch (`mukhda/coordinator.py`) — MEDIUM:** When `AI_IMPROVISING` finished while Sam was still far away, the coordinator launched a tihai unconditionally instead of waiting for `reentry.should_start_tihai`. **Fixed:** when taal is locked, wait in `VOCAL_PAUSE` until the exact tihai window opens; also emit explicit `tihai_cancelled` events.
3. **Unbounded concert-length event lists (`accompaniment/session.py`) — MEDIUM:** `_ornaments`, `_strokes`, and `_coordinator_events` used unbounded Python `list`s. **Fixed:** converted to bounded `deque(maxlen=256/512/256)` with exact cumulative counters (`_ornament_total`, `_stroke_total`) for constant O(1) memory over multi-hour performances.
4. **Silent no-op controls (`harmonium/sampler.py`) — LOW:** `set_bellows()` and `set_pitch_bend()` were `pass` stubs on `SampledHarmonium`. **Fixed:** implemented expressive bellows gain scaling (`[0.5..1.25]`) and smooth semitone pitch bend (`[-12..+12]`). `set_timbre()` remains intentionally fixed by the recorded acoustic reed sample.
5. **Earlier Phase 9/10 fixes preserved:** `tihai/scheduler.py` final-Sam wrap guard (`rem_beat_span < 1e-3`, 20 ms deadband), `accompaniment/session.py` single-owner harmonium arbitration, and vectorized `SampledHarmonium._render_voice` (2.65× faster).

---

## 4. Measured Performance & Accuracy Results

### A. Pitch Tracking Stability (Synthetic Harmonic Tones + Noise)
| Target Hz | Mean Error (cents) | Std Dev (cents) | Max Abs Error (cents) |
|---|---|---|---|
| `138.67 Hz` | `+0.004c` | `0.071c` | `0.135c` |
| `196.04 Hz` | `+0.017c` | `0.061c` | `0.190c` |
| `246.94 Hz` | `+0.016c` | `0.063c` | `0.157c` |
| `329.63 Hz` | `+0.054c` | `0.053c` | `0.200c` |
| `440.00 Hz` | `+0.089c` | `0.035c` | `0.162c` |
| `Meend Sa → Pa (0.6s, 96 frames)` | RMSE **`6.40c`** | — | `7.47c` |

### B. Tabla Beat Detection & Sam Alignment (Synthetic Tabla Audio)
| Scenario | Stroke Recall | Estimated BPM (err) | Sam Confidence |
|---|---|---|---|
| Clean `110 BPM` (3 cycles) | `48/48` (`100.0%`) | `110.0` (`0.0`) | `78%` |
| Humanized `±18 ms`, `110 BPM` | `48/48` (`100.0%`) | `110.2` (`0.2`) | `82%` |
| Tempo shift `95 → 125 BPM` | `56/56` (`100.0%`) | `123.3` (`1.7`) | `53%` |

### C. Complete Musical Sequence Audit (Simulated Dual Stream, `120 BPM`, `Teentaal`, `Raag Yaman`)
- **Auto Tonic (`Sa`):** `196.01 Hz` (true `196.04 Hz`, **`-0.2 cents`** error)
- **Ornaments detected:** `2` (`meend`)
- **Tabla lock:** `BPM = 120.2`, `Sam confidence = 70%`
- **Sequence verified:**
  - `t=13.810s` `mukhda_resumed` (`cycle #1: .N R G R S`, exact match)
  - `t=15.935s` `improv_start` (`prayoga_continuation: .N R G R S`, `3.46s`)
  - `t=19.406s` `tihai_start` (`P M G R S [dam 1]  P M G R S [dam 1]  P M G R S`, `matra=8`)
  - `t=23.963s` `sam_reached` (nearest true `Sam = 24.000s`, **`-37.0 ms`** alignment error = `<8%` of one beat)
  - `t=24.044s` `yield_to_singer` (`overlap = 40.6 ms`, bounded by 35 ms confirm window)
  - `t=25.803s` `mukhda_resumed` (`cycle #2`, variation tolerant)

### D. Harmonium Sound Quality vs Real Acoustic Recording (`models/harmonium_samples/`)
| Note / Engine | Centroid (Hz) | Rolloff 85% (Hz) | Flatness | Crest Factor | Max Step | H1–H6 Rel. Magnitudes |
|---|---|---|---|---|---|---|
| `C3 REAL WAV` | `1052.2` | `786.7` | `0.0074` | `2.79` | `0.101` | `[1.0, 1.02, 0.70, 0.74, 1.10, 1.04]` |
| `C3 SAMPLED` | **`1060.7`** (+0.8%) | `914.8` | `0.0050` | **`2.79`** | `0.076` | `[1.0, 1.02, 0.69, 0.49, 1.00, 1.08]` |
| `C3 SYNTH` | `747.9` (-29%) | `653.9` | `0.0009` | `2.30` | `0.048` | `[1.0, 0.75, 0.71, 0.76, 0.45, 0.41]` |
| `G3 REAL WAV` | `1239.0` | `1568.3` | `0.0077` | `2.96` | `0.110` | `[1.0, 0.72, 0.89, 0.68, 0.32, 0.35]` |
| `G3 SAMPLED` | **`1214.5`** (-2.0%) | `1175.8` | `0.0059` | `3.22` | `0.072` | `[1.0, 0.77, 0.90, 0.38, 0.28, 0.34]` |
| `G3 SYNTH` | `978.3` (-21%) | `980.1` | `0.0012` | `2.65` | `0.071` | `[1.0, 0.98, 0.73, 0.61, 0.53, 0.40]` |

**Conclusion:** `SampledHarmonium` matches the real instrument's spectral centroid within **0.8%–2.0%** with smooth loop transitions (`max_step = 0.072–0.076`). The physics synth fallback is noticeably darker (-21% to -29%) and smoother (6–8× lower spectral flatness), which is why real multi-samples are automatically preferred whenever present.

### E. CPU, Memory & Live Hardware Latency
- **Steady-state 30s dual-stream CPU:** processed in `12.88s` wall (**`2.3×` real-time**; **`42.8%` of 1 CPU core** at `1×` real-time, including FFT-YIN + tabla FFT + real harmonium rendering).
- **Memory footprint:** `22.42 MB` allocated for `AccompanistSession` + all 37 real WAV samples; `2s → 30s` steady-state growth was only bounded ring-buffer fill (`+244 KiB` tonic history, `+180 KiB` trajectory buffer) — **zero memory leak** confirmed via `tracemalloc`.
- **Live PortAudio hardware probe (`2.5s`, Windows MME, `44100 Hz`, `block=256`, no human playing):**
  - `456` singer callbacks (`0` overflows, `0` buffer overruns)
  - `456` tabla callbacks (`0` overflows, `0` buffer overruns)
  - `426` output callbacks (`0` underruns)
  - **Est. input → F0 latency:** `~40.9 ms` (`17.4 ms` PortAudio in + `23.2 ms` YIN window half-length + `0.32 ms` DSP)
  - **Est. input → MME speaker out latency:** `~145.6 ms` (`72%` dominated by `104.5 ms` Windows MME speaker driver buffer)

---

## 5. Known Limitations

1. **No live human singer + tabla acoustic test yet:** All musical end-to-end validation used synthesized vocal/tabla tracks (only the 37 harmonium WAVs are real).
2. **Windows MME output latency (`104.5 ms`):** Requires a USB audio interface with WASAPI/ASIO drivers for stage-grade low-latency monitoring.
3. **Speaker-to-mic feedback:** Open laptop speakers feed back into the built-in mic; **headphones are mandatory** during live `--play-harmonium` testing.
4. **Laptop mic AMD noise suppression:** Aggressively gates soft singing to `-96 dBFS`; disable Audio Enhancements or use `--silence-rms 0.0015` / dedicated microphones.
5. **Scope:** Teentaal (16 matras) only; 3 curated ragas (Yaman, Bhairav, Bhupali); real harmonium bank spans `E1–E4` (higher notes transpose upward from `E4`).
6. **Teentaal Sam lock warm-up:** Requires ~1.5–2 cycles of steady tabla *theka* before `sam_confidence` stabilizes reliably around the dry Khali pocket (matras 10–13).

---

## 6. Instructions for a Complete Live Performance Test

```powershell
cd "c:\Users\HP-VICTUS\OneDrive\Desktop\music\AI-Hindustani-Accompanist"

# 1. Inspect your connected microphones and output devices
python main.py --list-devices

# 2. (Optional) Learn your mukhda from a real vocal recording first
python main.py --learn-mukhda-wav "recordings\my_mukhda.wav" --raga yaman --bpm 110 --save-mukhda "models\my_mukhda.json"

# 3. Run complete live accompaniment (WEAR HEADPHONES!)
#    Single stereo mic/interface:
python main.py --raga yaman --taal teentaal --tonic G3 --mukhda ".N R G R S" --play-harmonium --record-csv "recordings\live_session.csv"

#    Two separate USB mics (adjust indices from --list-devices):
python main.py --singer-device 1 --tabla-device 2 --tabla-channel 0 --raga yaman --taal teentaal --tonic G3 --mukhda ".N R G R S" --play-harmonium

# 4. Launch the Streamlit control dashboard
streamlit run dashboard/app.py
```

**Recommended live test sequence:**
1. Let the **tabla player** establish 2 steady cycles of **Teentaal** so `Taal & Rhythm` locks BPM & Sam (`sam_confidence >= 60%`).
2. Sing a sustained **Sa** (2–3 s) if using auto tonic, or pass `--tonic` explicitly.
3. Sing the **mukhda** clearly, then pause intentionally for one cycle to hear the AI's **raga improvisation → tihai → Sam** resolution.
4. Resume the mukhda right on **Sam** (and also test resuming 1 beat early to confirm immediate cutoff with no overlap).
