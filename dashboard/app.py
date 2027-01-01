"""Streamlit Control Dashboard for the AI Hindustani Classical Harmonium Accompanist.

Launch with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from accompaniment.session import AccompanistSession, create_harmonium_engine
from audio.devices import format_device_table, list_devices
from audio.replay import analyze_vocal_file, load_mono_audio
from config.settings import load_config
from dashboard.trajectory_plot import save_trajectory_plot
from harmonium.output import render_demo_wav
from harmonium.registers import REGISTERS
from mukhda.profile import (
    MukhdaProfile,
    analyze_mukhda_structure,
    learn_mukhda_from_wav,
    save_mukhda,
)
from mukhda.renderer import render_full_flow_wav
from music.swara import parse_tonic_spec
from raga.improviser import RagaImproviser
from raga.player import render_raga_demo_wav
from raga.raga_definition import RAGAS
from rhythm.stroke_detector import TablaStrokeDetector
from rhythm.taal import TAALS
from rhythm.taal_tracker import TaalTracker
from tihai.generator import TihaiGenerator
from tihai.renderer import render_tihai_demo_wav

st.set_page_config(
    page_title="AI Hindustani Harmonium Accompanist",
    page_icon="🎹",
    layout="wide",
)

st.title("AI Hindustani Classical Harmonium Accompanist")
st.caption(
    "Phases 1–10 Integrated Control Dashboard · Dual mic capture · Continuous F0 & ornaments · "
    "Real harmonium samples · Raga improvisation · Adaptive Teentaal · Exact Sam tihai · Mukhda re-entry"
)

# --- Sidebar Manual Overrides ---
st.sidebar.header("Performance Overrides")
raga_key = st.sidebar.selectbox(
    "Raga",
    options=sorted(RAGAS.keys()),
    index=sorted(RAGAS.keys()).index("yaman"),
    format_func=lambda k: f"{RAGAS[k].name} ({RAGAS[k].thaat})",
)
taal_key = st.sidebar.selectbox("Taal", options=sorted(TAALS.keys()), format_func=lambda k: TAALS[k].name)
tonic_mode = st.sidebar.radio("Tonic (Sa)", options=["Manual", "Auto"], horizontal=True)
tonic_str = (
    st.sidebar.text_input("Manual Sa (note or Hz)", value="G3")
    if tonic_mode == "Manual"
    else ""
)
tuning = st.sidebar.selectbox("Tuning", options=["just", "equal"], index=0)

default_mukhda = {"yaman": ".N R G R S", "bhairav": "G m r S", "bhupali": "P G R S"}.get(raga_key, ".N R G R S")
mukhda_notation = st.sidebar.text_input("Mukhda Notation", value=default_mukhda)
bpm = st.sidebar.slider("Reference BPM (demos / fallback)", min_value=50, max_value=180, value=110, step=5)
start_matra = st.sidebar.slider("Tihai Start Matra", min_value=1, max_value=16, value=7)

st.sidebar.divider()
st.sidebar.header("Harmonium Controls")
accomp_mode = st.sidebar.selectbox(
    "Live Performance Mode",
    options=["intelligent_accompaniment", "melody_following"],
    index=0,
    format_func=lambda m: "Intelligent Accompaniment (Sathi)" if m == "intelligent_accompaniment" else "Melody Following",
)
enable_drone = st.sidebar.checkbox("Mandra Sa Drone Support", value=True)
h_mode = st.sidebar.selectbox("Synth Glide Mode", options=["hybrid", "continuous", "keyboard"], index=0)
h_reg = st.sidebar.selectbox("Synth Register (fallback)", options=sorted(REGISTERS.keys()), index=sorted(REGISTERS.keys()).index("coupled_bm"))
h_vol = st.sidebar.slider("Volume", min_value=0.0, max_value=1.0, value=0.65, step=0.05)

sample_dir = ROOT / "models" / "harmonium_samples"
real_wavs = sorted(sample_dir.glob("*.wav")) if sample_dir.is_dir() else []
st.sidebar.info(
    f"Harmonium bank: **{len(real_wavs)} real recorded notes** (`E1–E4`)"
    if real_wavs
    else "Harmonium bank: calibrated physics synth (no sample WAVs found)"
)


def _build_cfg():
    cfg = load_config(ROOT / "config" / "default_config.yaml")
    cfg.raga.name = raga_key
    cfg.taal.name = taal_key
    cfg.music.tuning = tuning
    cfg.harmonium.mode = h_mode
    cfg.harmonium.accompaniment_mode = accomp_mode
    cfg.harmonium.enable_drone = enable_drone
    cfg.harmonium.register = h_reg
    cfg.harmonium.volume = h_vol
    cfg.mukhda.notation = mukhda_notation.strip() or None
    if tonic_mode == "Manual" and tonic_str.strip():
        try:
            cfg.music.tonic_hz = parse_tonic_spec(tonic_str.strip())
        except ValueError as exc:
            st.sidebar.error(f"Invalid tonic: {exc}")
            cfg.music.tonic_hz = 196.04
    else:
        cfg.music.tonic_hz = None
    return cfg


def _get_sa_hz(cfg) -> float:
    return float(cfg.music.tonic_hz) if cfg.music.tonic_hz is not None else 196.04


tab_overview, tab_studio, tab_analyzer, tab_health = st.tabs(
    ["Live Status & Flow", "Accompaniment Studio", "Vocal / Tabla Analyzer", "System Health & Report"]
)

# --- Tab 1: Live Status Overview ---
with tab_overview:
    st.subheader("System Telemetry & Performance State")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Raga", RAGAS[raga_key].name, f"Vadi: {RAGAS[raga_key].vadi} · Samvadi: {RAGAS[raga_key].samvadi}")
    c2.metric("Selected Taal", TAALS[taal_key].name, f"{TAALS[taal_key].num_matras} matras")
    c3.metric("Tonic (Sa)", f"{tonic_str or 'Auto'}", f"tuning={tuning}")
    c4.metric("Harmonium Mode", h_mode, f"vol={int(h_vol * 100)}%")

    st.divider()
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Expected Performance Cycle**")
        st.code(
            f"Mukhda ({mukhda_notation}) -> Vocal Pause -> "
            f"AI Improvisation ({RAGAS[raga_key].name}) -> "
            f"Exact Tihai -> Sam (matra 1) -> Singer Resumes Mukhda",
            language=None,
        )
        st.markdown("**Launch Real-Time Audio Loop (CLI)**")
        sa_flag = f"--tonic {tonic_str}" if (tonic_mode == "Manual" and tonic_str.strip()) else ""
        drone_flag = "" if enable_drone else "--no-drone"
        st.code(
            f'python main.py --accompaniment-mode {accomp_mode} {drone_flag} '
            f'--raga {raga_key} --taal {taal_key} {sa_flag} '
            f'--mukhda "{mukhda_notation}" --play-harmonium',
            language="powershell",
        )
        st.caption(
            "Use headphones during live `--play-harmonium` testing to prevent speaker-to-mic feedback loops."
        )
    with col_r:
        st.markdown("**Live Subsystem Indicators (populated during real-time CLI / audio session)**")
        st.table(
            [
                {"Subsystem": "Singer Mic (Ch 1)", "Status": "Ready (run CLI for live PortAudio callback)"},
                {"Subsystem": "Tabla Mic (Ch 2)", "Status": "Ready (independent stream / stereo ch 2)"},
                {"Subsystem": "Vocalist State", "Status": "IDLE / SINGER_ACTIVE / BREATH_PAUSE / PHRASE_END / AI_ACCOMPANYING / SINGER_REENTRY"},
                {"Subsystem": "Harmonium Owner", "Status": "Single-owner arbiter (follower <-> coordinator)"},
                {"Subsystem": "Tihai Status", "Status": "IDLE / SCHEDULED / PLAYING / ADAPTED / COMPLETED / CANCELLED"},
                {"Subsystem": "Mukhda Flow", "Status": "LISTENING -> MUKHDA_DETECTED -> VOCAL_PAUSE -> AI_IMPROVISING -> AI_TIHAI -> SAM_LANDING"},
            ]
        )

    st.markdown("**Connected Audio Devices**")
    try:
        devs = list_devices(input_only=False)
        st.code(format_device_table(devs), language=None)
    except Exception as exc:
        st.warning(f"Could not query audio devices: {exc}")

# --- Tab 2: Accompaniment Studio ---
with tab_studio:
    st.subheader("Interactive Demo Generator (Real Harmonium Samples)")
    cfg = _build_cfg()
    sa_hz = _get_sa_hz(cfg)
    rec_dir = ROOT / "recordings"
    rec_dir.mkdir(exist_ok=True)

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Render Raga Improvisation", use_container_width=True):
        with st.spinner(f"Generating 4 rule-validated {RAGAS[raga_key].name} phrases..."):
            eng = create_harmonium_engine(cfg, base_dir=ROOT)
            imp = RagaImproviser(raga=raga_key, tuning=tuning, seed=42)
            phrases = [imp.generate_response(window_s=3.0, sa_hz=sa_hz) for _ in range(4)]
            out_wav = rec_dir / f"dashboard_{raga_key}_improv.wav"
            render_raga_demo_wav(out_wav, phrases, eng, sample_rate=cfg.audio.sample_rate, sa_hz=sa_hz)
        st.success(f"Generated {out_wav.name}")
        for i, p in enumerate(phrases, 1):
            st.write(f"Phrase #{i} (`{p.strategy}`): `{' '.join(p.symbols)}` — valid={p.validation.valid} (score={p.validation.adherence_score:.2f})")
        st.audio(str(out_wav))

    if b2.button("Render Exact Tihai", use_container_width=True):
        with st.spinner("Solving exact Sam-synchronized tihai..."):
            eng = create_harmonium_engine(cfg, base_dir=ROOT)
            gen = TihaiGenerator(raga=raga_key, taal=taal_key, tuning=tuning)
            plan = gen.generate(start_matra=start_matra, bpm=float(bpm), sa_hz=sa_hz)
            out_wav = rec_dir / f"dashboard_{raga_key}_tihai.wav"
            render_tihai_demo_wav(out_wav, plan, eng, sample_rate=cfg.audio.sample_rate, with_taal_clicks=True)
        st.success(f"Pattern: `{plan.format_notation()}` · Sam at `+{plan.total_duration_s:.3f}s`")
        st.audio(str(out_wav))

    if b3.button("Render Full Phase 9 Flow", use_container_width=True):
        with st.spinner("Rendering Mukhda -> Pause -> Improv -> Tihai -> Sam -> Resumed Mukhda..."):
            eng = create_harmonium_engine(cfg, base_dir=ROOT)
            prof = MukhdaProfile.from_notation(
                mukhda_notation, raga_key=raga_key, taal_key=taal_key, tuning=tuning, bpm=float(bpm), sa_hz=sa_hz
            )
            out_wav = rec_dir / f"dashboard_{raga_key}_full_flow.wav"
            rep = render_full_flow_wav(
                out_wav, prof, eng, bpm=float(bpm), sa_hz=sa_hz, sample_rate=cfg.audio.sample_rate, tuning=tuning
            )
        st.success(
            f"Full flow ({rep.total_duration_s:.2f}s) · Sam at `{rep.sam_time_s:.3f}s` · "
            f"Resumed mukhda at `{rep.resumed_mukhda_time_s:.3f}s`"
        )
        st.write(f"- **Mukhda:** `{rep.mukhda_notation}`")
        st.write(f"- **Improvisation:** `{rep.improv_notation}`")
        st.write(f"- **Tihai:** `{rep.tihai_notation}`")
        st.audio(str(out_wav))

    if b4.button("Render Harmonium Demo", use_container_width=True):
        with st.spinner("Rendering harmonium reference demo..."):
            out_wav = rec_dir / "dashboard_harmonium_demo.wav"
            sdir = str(sample_dir) if real_wavs else None
            render_demo_wav(out_wav, sa_hz=138.67 if sdir else sa_hz, sample_rate=cfg.audio.sample_rate, register=h_reg, volume=h_vol, sample_dir=sdir)
        st.success(f"Generated {out_wav.name}")
        st.audio(str(out_wav))

# --- Tab 3: Offline Vocal & Tabla Analyzer ---
with tab_analyzer:
    st.subheader("Analyze Recorded Vocal or Tabla Audio")
    cfg = _build_cfg()
    u_col1, u_col2 = st.columns(2)

    with u_col1:
        st.markdown("**Vocal Recording (Phases 1–5 + Learn Mukhda)**")
        v_file = st.file_uploader("Upload vocal (.wav / .flac / .mp3)", type=["wav", "flac", "mp3", "m4a"], key="vocal_up")
        if v_file is not None and st.button("Analyze Vocal Recording"):
            with tempfile.NamedTemporaryFile(suffix=Path(v_file.name).suffix, delete=False) as tf:
                tf.write(v_file.read())
                tmp_v = Path(tf.name)
            with st.spinner("Running FFT-YIN, tonic detection, ornaments, phrase & mukhda analysis..."):
                res = analyze_vocal_file(tmp_v, cfg)
                plot_path = tmp_v.with_suffix(".png")
                save_trajectory_plot(res.points, res.ornaments, plot_path, title=v_file.name, tuning=tuning, sa_hz=res.tonic.sa_hz)
            st.image(str(plot_path), caption=f"Continuous pitch trajectory: {v_file.name}")
            st.write(f"- **Tonic (Sa):** `{res.tonic.sa_hz:.2f} Hz` ({res.tonic.note_label}, source={res.tonic.source})" if res.tonic.sa_hz else "- **Tonic:** not locked")
            st.write(f"- **Voiced:** `{res.voiced_ratio * 100:.1f}%` · **DSP mean/p95:** `{res.dsp_mean_ms:.2f}/{res.dsp_p95_ms:.2f} ms`")
            st.write(f"- **Ornaments:** `{len(res.ornaments)}` · **Phrases:** `{len(res.phrases)}`")
            try:
                learned = learn_mukhda_from_wav(tmp_v, cfg, raga_key=raga_key, taal_key=taal_key, bpm=float(bpm))
                ms = analyze_mukhda_structure(learned, taal_key=taal_key)
                saved = save_mukhda(learned, ROOT / "models" / f"{Path(v_file.name).stem}_mukhda.json")
                st.success(f"Learned mukhda: `{' '.join(learned.swara_sequence)}` (direction={ms.contour_direction}, saved to `{saved.name}`)")
            except Exception as exc:
                st.info(f"Mukhda auto-learning skipped: {exc}")
            tmp_v.unlink(missing_ok=True)
            plot_path.unlink(missing_ok=True)

    with u_col2:
        st.markdown("**Tabla Recording (Phase 7: Strokes, BPM & Sam)**")
        t_file = st.file_uploader("Upload tabla (.wav / .flac / .mp3)", type=["wav", "flac", "mp3"], key="tabla_up")
        if t_file is not None and st.button("Analyze Tabla Recording"):
            with tempfile.NamedTemporaryFile(suffix=Path(t_file.name).suffix, delete=False) as tf:
                tf.write(t_file.read())
                tmp_t = Path(tf.name)
            with st.spinner("Detecting tabla strokes and aligning taal cycle..."):
                samples, _ = load_mono_audio(tmp_t, target_sr=cfg.audio.sample_rate)
                det = TablaStrokeDetector(sample_rate=cfg.audio.sample_rate)
                trk = TaalTracker(taal=taal_key)
                bs = cfg.audio.block_size
                for start in range(0, samples.shape[0], bs):
                    for s in det.push_samples(samples[start : start + bs]):
                        trk.on_stroke(s)
                for s in det.flush():
                    trk.on_stroke(s)
                st_out = trk.advance(samples.shape[0] / float(cfg.audio.sample_rate))
            st.write(f"- **Detected strokes:** `{st_out.stroke_count}`")
            st.write(f"- **Estimated BPM:** `{st_out.estimated_bpm}` (conf=`{st_out.tempo_confidence * 100:.0f}%`)")
            st.write(f"- **Sam confidence:** `{st_out.sam_confidence * 100:.0f}%` · **Cycles:** `{st_out.cycle_count}`")
            st.code(trk.format_matra_grid(), language=None)
            tmp_t.unlink(missing_ok=True)

# --- Tab 4: System Health & Report ---
with tab_health:
    st.subheader("Phase 10 Validation Report & Known Limitations")
    report_path = ROOT / "docs" / "PHASE10_REPORT.md"
    if report_path.exists():
        st.markdown(report_path.read_text(encoding="utf-8"))
    else:
        st.info("Validation report not yet generated (`docs/PHASE10_REPORT.md`).")
