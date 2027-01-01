"""Streamlit Control Dashboard for the AI Hindustani Classical Harmonium Accompanist.

Features:
- Searchable dropdowns for Raga (35+ across all 10 thaats), Taal (15+),
  Tonic / Sa (Auto by default — never stuck on G3!), Vocal Register, and Performance Mode.
- Displays full musical structure for the selected raga and rhythmic structure for the taal.
- Add / edit custom ragas and custom taals (saved to models/custom_*.json).
- 1-click real-sample harmonium demos, offline vocal/tabla analyzer with frequency graph,
  and system validation report.

Launch with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from accompaniment.session import create_harmonium_engine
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
from music.swara import hz_to_western_note, parse_tonic_spec
from raga.catalog import ALL_SWARAS
from raga.improviser import RagaImproviser
from raga.player import render_raga_demo_wav
from raga.raga_definition import (
    RAGAS,
    THAATS,
    RagaDefinition,
    save_custom_raga,
)
from rhythm.stroke_detector import TablaStrokeDetector
from rhythm.taal import TAALS, TaalDefinition, save_custom_taal
from rhythm.taal_tracker import TaalTracker
from tihai.generator import TihaiGenerator
from tihai.renderer import render_tihai_demo_wav

VOCAL_REGISTERS: dict[str, tuple[float, float]] = {
    "Wide / Full (C2–C6, 65–1050 Hz)": (65.0, 1050.0),
    "Low / Mandra (C2–C4, 65–265 Hz)": (65.0, 265.0),
    "Middle / Madhya (G2–G4, 95–400 Hz)": (95.0, 400.0),
    "High / Taar (C3–C6, 128–1050 Hz)": (128.0, 1050.0),
}

TONIC_OPTIONS: list[str] = [
    "Auto (Detect from singing)",
    "C2", "C#2", "D2", "D#2", "E2", "F2", "F#2", "G2", "G#2", "A2", "A#2", "B2",
    "C3", "C#3", "D3", "D#3", "E3", "F3", "F#3", "G3", "G#3", "A3", "A#3", "B3",
    "C4", "C#4", "D4", "D#4", "E4", "F4", "F#4", "G4", "G#4", "A4", "A#4", "B4",
    "C5",
]

st.set_page_config(
    page_title="AI Hindustani Harmonium Accompanist",
    page_icon="🎹",
    layout="wide",
)

st.title("AI Hindustani Classical Harmonium Accompanist")
st.caption(
    f"{len(RAGAS)} Hindustani Ragas across all {len(THAATS)} Thaats · "
    f"{len(TAALS)} Hindustani Taals · Continuous FFT-YIN F0 (65–1100 Hz) · "
    "Simultaneous Sathi Accompaniment · Real Harmonium Sample Bank"
)

# --- Sidebar Searchable Selectors ---
st.sidebar.header("Performance Setup")

raga_options = sorted(RAGAS.keys(), key=lambda k: (RAGAS[k].thaat, RAGAS[k].name))
raga_key = st.sidebar.selectbox(
    "1. Select Raga (searchable)",
    options=raga_options,
    index=raga_options.index("yaman") if "yaman" in raga_options else 0,
    format_func=lambda k: f"{RAGAS[k].name} — {RAGAS[k].thaat} Thaat",
)
sel_raga = RAGAS[raga_key]

taal_options = sorted(TAALS.keys(), key=lambda k: (TAALS[k].num_matras, TAALS[k].name))
taal_key = st.sidebar.selectbox(
    "2. Select Taal (searchable)",
    options=taal_options,
    index=taal_options.index("teentaal") if "teentaal" in taal_options else 0,
    format_func=lambda k: f"{TAALS[k].name} ({TAALS[k].num_matras} matras)",
)
sel_taal = TAALS[taal_key]

tonic_choice = st.sidebar.selectbox(
    "3. Select Tonic / Sa (searchable)",
    options=TONIC_OPTIONS,
    index=0,  # Default to AUTO — never locked to G3!
)
custom_hz = st.sidebar.text_input("Or custom Sa in Hz (optional)", value="")

reg_label = st.sidebar.selectbox(
    "4. Select Vocal Register (searchable)",
    options=list(VOCAL_REGISTERS.keys()),
    index=0,
)
reg_fmin, reg_fmax = VOCAL_REGISTERS[reg_label]

accomp_mode = st.sidebar.selectbox(
    "5. Select Performance Mode",
    options=["real_keys", "intelligent_accompaniment", "melody_following"],
    index=0,
    format_func=lambda m: (
        "Real Harmonium Keys (Pure Separate Samples)"
        if m == "real_keys"
        else ("Intelligent Accompaniment (Sathi)" if m == "intelligent_accompaniment" else "Melody Following (Continuous)")
    ),
)

enable_drone = st.sidebar.checkbox("Mandra Sa Drone Support", value=True)
tuning = st.sidebar.selectbox("Swara Tuning", options=["just", "equal"], index=0)
bpm = st.sidebar.slider("Reference BPM (demos / fallback)", min_value=45, max_value=200, value=int(sel_taal.default_bpm), step=1)
start_matra = st.sidebar.slider("Tihai Start Matra", min_value=1, max_value=sel_taal.num_matras, value=min(7, sel_taal.num_matras))
mukhda_notation = st.sidebar.text_input(
    "Mukhda Notation",
    value=" ".join(sel_raga.pakad[: min(5, len(sel_raga.pakad))]),
)

st.sidebar.divider()
h_reg = st.sidebar.selectbox("Synth Register (fallback)", options=sorted(REGISTERS.keys()), index=sorted(REGISTERS.keys()).index("coupled_bm"))
h_vol = st.sidebar.slider("Harmonium Volume", min_value=0.0, max_value=1.0, value=0.65, step=0.05)

sample_dir = ROOT / "models" / "harmonium_samples"
real_wavs = sorted(sample_dir.glob("*.wav")) if sample_dir.is_dir() else []
st.sidebar.info(
    f"Harmonium bank: **{len(real_wavs)} real recorded notes** (`E1–E4`)"
    if real_wavs
    else "Harmonium bank: calibrated synth fallback"
)


def _selected_tonic_hz() -> float | None:
    if custom_hz.strip():
        try:
            return parse_tonic_spec(custom_hz.strip())
        except ValueError as exc:
            st.sidebar.error(f"Invalid custom Sa: {exc}")
            return None
    if tonic_choice.startswith("Auto"):
        return None
    return parse_tonic_spec(tonic_choice)


def _build_cfg():
    cfg = load_config(ROOT / "config" / "default_config.yaml")
    cfg.raga.name = raga_key
    cfg.taal.name = taal_key
    cfg.music.tuning = tuning
    cfg.music.tonic_hz = _selected_tonic_hz()
    cfg.pitch.fmin_hz = reg_fmin
    cfg.pitch.fmax_hz = reg_fmax
    cfg.harmonium.accompaniment_mode = accomp_mode
    cfg.harmonium.enable_drone = enable_drone
    cfg.harmonium.register = h_reg
    cfg.harmonium.volume = h_vol
    cfg.mukhda.notation = mukhda_notation.strip() or None
    return cfg


def _demo_sa_hz(cfg) -> float:
    return float(cfg.music.tonic_hz) if cfg.music.tonic_hz is not None else 196.04


tab_overview, tab_analyzer, tab_studio, tab_custom, tab_health = st.tabs(
    [
        "Raga, Taal & Live Setup",
        "Pitch Diagnostic & Analyzer",
        "Accompaniment Studio",
        "Custom Raga / Taal Editor",
        "Audit & Reports",
    ]
)

# --- Tab 1: Complete Raga & Taal Musical Information ---
with tab_overview:
    col_raga, col_taal = st.columns(2)
    with col_raga:
        st.subheader(f"🎼 {sel_raga.name}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Thaat", sel_raga.thaat)
        m2.metric("Vadi / Samvadi", f"{sel_raga.vadi} / {sel_raga.samvadi}")
        m3.metric("Jati", sel_raga.jati)
        st.markdown(f"**Performance Time:** {sel_raga.time_of_day}")
        st.markdown(f"**Aroha:** `{' '.join(sel_raga.aroha)}`")
        st.markdown(f"**Avaroha:** `{' '.join(sel_raga.avaroha)}`")
        st.markdown(f"**Pakad:** `{' '.join(sel_raga.pakad)}`")
        st.markdown(f"**Nyasa Swaras:** `{' '.join(sorted(sel_raga.nyasa_swaras))}`")
        st.markdown(f"**Varjit Swaras:** `{' '.join(sorted(sel_raga.varjit_swaras)) or 'None'}`")
        if sel_raga.characteristic_phrases:
            st.markdown("**Characteristic Movements (*Prayogas*):**")
            for ph in sel_raga.characteristic_phrases:
                st.code(" ".join(ph), language=None)
        if sel_raga.ornament_notes:
            st.info(f"**Ornaments & Phrasing:** {sel_raga.ornament_notes}")
        if sel_raga.directional_notes:
            st.caption(f"**Directional Notes:** {sel_raga.directional_notes}")

    with col_taal:
        st.subheader(f"🥁 {sel_taal.name}")
        t1, t2, t3 = st.columns(3)
        t1.metric("Matras", sel_taal.num_matras)
        t2.metric("Vibhags", " + ".join(str(v) for v in sel_taal.vibhags))
        t3.metric("Default BPM", int(sel_taal.default_bpm))
        st.markdown(
            f"**Sam:** Matra `{sel_taal.sam_matra}` · "
            f"**Tali:** `{sorted(sel_taal.tali_matras)}` · "
            f"**Khali:** `{sorted(sel_taal.khali_matras) or 'None'}`"
        )
        st.markdown("**Theka Structure (`X`=Sam, `T`=Tali, `0`=Khali):**")
        st.code(sel_taal.format_structure(), language=None)
        st.markdown(f"**Available Layakari:** {', '.join(sel_taal.layakari)}")
        if sel_taal.notes:
            st.info(sel_taal.notes)

    st.divider()
    st.markdown("**Launch Real-Time Simultaneous Accompaniment (Wear Headphones!)**")
    sa_cli = f"--tonic {custom_hz.strip() or tonic_choice}" if (custom_hz.strip() or not tonic_choice.startswith("Auto")) else ""
    drone_cli = "" if enable_drone else "--no-drone"
    st.code(
        f'python main.py --accompaniment-mode {accomp_mode} {drone_cli} '
        f'--raga {raga_key} --taal {taal_key} {sa_cli} '
        f'--fmin {reg_fmin:g} --fmax {reg_fmax:g} '
        f'--mukhda "{mukhda_notation}" --play-harmonium',
        language="powershell",
    )
    with st.expander("Connected Audio Devices"):
        try:
            st.code(format_device_table(list_devices(input_only=False)), language=None)
        except Exception as exc:
            st.warning(f"Could not query devices: {exc}")

# --- Tab 2: Live/Offline Pitch Diagnostic & Frequency Graph ---
with tab_analyzer:
    st.subheader("Pitch Frequency Graph (Raw Hz + Note + Hindustani Swara)")
    cfg = _build_cfg()
    u1, u2 = st.columns(2)
    with u1:
        v_file = st.file_uploader("Upload vocal recording (.wav / .flac / .mp3 / .m4a)", type=["wav", "flac", "mp3", "m4a"], key="vocal_up")
        if v_file is not None and st.button("Analyze Pitch & Ornaments"):
            with tempfile.NamedTemporaryFile(suffix=Path(v_file.name).suffix, delete=False) as tf:
                tf.write(v_file.read())
                tmp_v = Path(tf.name)
            with st.spinner("Running continuous FFT-YIN across full register..."):
                res = analyze_vocal_file(tmp_v, cfg)
                plot_path = tmp_v.with_suffix(".png")
                save_trajectory_plot(res.points, res.ornaments, plot_path, title=v_file.name, tuning=tuning, sa_hz=res.tonic.sa_hz)
            # Raw F0 Hz frequency graph (independent of tonic lock!)
            times = [p.timestamp_s for p in res.points if p.voiced]
            raw_hz = [p.raw_f0_hz for p in res.points if p.voiced]
            if times:
                fig, ax = plt.subplots(figsize=(9, 3.2))
                ax.plot(times, raw_hz, linewidth=1.4, label="Raw F0 (Hz)")
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Frequency (Hz)")
                ax.set_title(f"Continuous Raw F0 (Hz): min={min(raw_hz):.1f} Hz, max={max(raw_hz):.1f} Hz")
                ax.grid(alpha=0.3)
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
            st.image(str(plot_path), caption=f"Swara trajectory: {v_file.name}")
            if res.tonic.sa_hz:
                wn, wc = hz_to_western_note(res.tonic.sa_hz)
                st.write(f"- **Tonic (Sa):** `{res.tonic.sa_hz:.2f} Hz` ({wn} {wc:+.1f}¢, source=`{res.tonic.source}`)")
            st.write(f"- **Voiced:** `{res.voiced_ratio * 100:.1f}%` · **Ornaments:** `{len(res.ornaments)}` · **Phrases:** `{len(res.phrases)}`")
            try:
                learned = learn_mukhda_from_wav(tmp_v, cfg, raga_key=raga_key, taal_key=taal_key, bpm=float(bpm))
                ms = analyze_mukhda_structure(learned, taal_key=taal_key)
                saved = save_mukhda(learned, ROOT / "models" / f"{Path(v_file.name).stem}_mukhda.json")
                st.success(f"Learned mukhda: `{' '.join(learned.swara_sequence)}` ({ms.contour_direction}, saved `{saved.name}`)")
            except Exception as exc:
                st.info(f"Mukhda learning note: {exc}")
            tmp_v.unlink(missing_ok=True)
            plot_path.unlink(missing_ok=True)

    with u2:
        t_file = st.file_uploader("Upload tabla recording (.wav / .flac / .mp3)", type=["wav", "flac", "mp3"], key="tabla_up")
        if t_file is not None and st.button("Analyze Tabla & Taal"):
            with tempfile.NamedTemporaryFile(suffix=Path(t_file.name).suffix, delete=False) as tf:
                tf.write(t_file.read())
                tmp_t = Path(tf.name)
            with st.spinner(f"Tracking {sel_taal.name}..."):
                samples, _ = load_mono_audio(tmp_t, target_sr=cfg.audio.sample_rate)
                det = TablaStrokeDetector(sample_rate=cfg.audio.sample_rate)
                trk = TaalTracker(taal=taal_key)
                for start in range(0, samples.shape[0], cfg.audio.block_size):
                    for s in det.push_samples(samples[start : start + cfg.audio.block_size]):
                        trk.on_stroke(s)
                for s in det.flush():
                    trk.on_stroke(s)
                st_out = trk.advance(samples.shape[0] / float(cfg.audio.sample_rate))
            st.write(f"- **Detected strokes:** `{st_out.stroke_count}`")
            st.write(f"- **BPM:** `{st_out.estimated_bpm}` (conf=`{st_out.tempo_confidence * 100:.0f}%`)")
            st.write(f"- **Sam confidence:** `{st_out.sam_confidence * 100:.0f}%`")
            st.code(trk.format_matra_grid(), language=None)
            tmp_t.unlink(missing_ok=True)

# --- Tab 3: Accompaniment Studio ---
with tab_studio:
    st.subheader(f"Generate Audio Demos — {sel_raga.name} / {sel_taal.name}")
    cfg = _build_cfg()
    sa_hz = _demo_sa_hz(cfg)
    st.caption(f"Demo reference tonic: `{sa_hz:.2f} Hz` (live mode auto-detects Sa when set to Auto).")
    rec_dir = ROOT / "recordings"
    rec_dir.mkdir(exist_ok=True)

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Raga Improvisation", use_container_width=True):
        eng = create_harmonium_engine(cfg, base_dir=ROOT)
        imp = RagaImproviser(raga=raga_key, tuning=tuning, seed=42)
        phrases = [imp.generate_response(window_s=3.0, sa_hz=sa_hz) for _ in range(4)]
        out_wav = rec_dir / f"dashboard_{raga_key}_improv.wav"
        render_raga_demo_wav(out_wav, phrases, eng, sample_rate=cfg.audio.sample_rate, sa_hz=sa_hz)
        for i, p in enumerate(phrases, 1):
            st.write(f"#{i}: `{' '.join(p.symbols)}` (valid={p.validation.valid}, score={p.validation.adherence_score:.2f})")
        st.audio(str(out_wav))

    if b2.button("Exact Tihai", use_container_width=True):
        eng = create_harmonium_engine(cfg, base_dir=ROOT)
        gen = TihaiGenerator(raga=raga_key, taal=taal_key, tuning=tuning)
        plan = gen.generate(start_matra=start_matra, bpm=float(bpm), sa_hz=sa_hz)
        out_wav = rec_dir / f"dashboard_{raga_key}_{taal_key}_tihai.wav"
        render_tihai_demo_wav(out_wav, plan, eng, sample_rate=cfg.audio.sample_rate, with_taal_clicks=True)
        st.success(f"`{plan.format_notation()}` · Sam at `+{plan.total_duration_s:.3f}s`")
        st.audio(str(out_wav))

    if b3.button("Full Mukhda Flow", use_container_width=True):
        eng = create_harmonium_engine(cfg, base_dir=ROOT)
        prof = MukhdaProfile.from_notation(
            mukhda_notation, raga_key=raga_key, taal_key=taal_key, tuning=tuning, bpm=float(bpm), sa_hz=sa_hz
        )
        out_wav = rec_dir / f"dashboard_{raga_key}_{taal_key}_flow.wav"
        rep = render_full_flow_wav(out_wav, prof, eng, bpm=float(bpm), sa_hz=sa_hz, sample_rate=cfg.audio.sample_rate, tuning=tuning)
        st.success(f"Sam at `{rep.sam_time_s:.3f}s` · Resumed mukhda at `{rep.resumed_mukhda_time_s:.3f}s`")
        st.audio(str(out_wav))

    if b4.button("Harmonium Reference", use_container_width=True):
        out_wav = rec_dir / "dashboard_harmonium_demo.wav"
        sdir = str(sample_dir) if real_wavs else None
        render_demo_wav(out_wav, sa_hz=138.67 if sdir else sa_hz, sample_rate=cfg.audio.sample_rate, register=h_reg, volume=h_vol, sample_dir=sdir)
        st.audio(str(out_wav))

# --- Tab 4: Add / Edit Custom Ragas & Taals ---
with tab_custom:
    c_r, c_t = st.columns(2)
    with c_r:
        st.subheader("Add / Edit Custom Raga")
        with st.form("custom_raga_form"):
            cr_name = st.text_input("Raga Name", value="My Custom Raga")
            cr_thaat = st.selectbox("Thaat", options=list(THAATS) + ["Custom"])
            cr_jati = st.text_input("Jati", value="Audav-Audav")
            cr_vadi = st.text_input("Vadi", value="G")
            cr_samvadi = st.text_input("Samvadi", value="D")
            cr_time = st.text_input("Time of day", value="Evening")
            cr_aroha = st.text_input("Aroha (space-separated)", value="S R G P D S'")
            cr_avaroha = st.text_input("Avaroha (space-separated)", value="S' D P G R S")
            cr_pakad = st.text_input("Pakad (space-separated)", value="G R S .D S R G")
            cr_notes = st.text_area("Ornament / phrase notes", value="")
            if st.form_submit_button("Save Custom Raga"):
                try:
                    ar = tuple(cr_aroha.split())
                    av = tuple(cr_avaroha.split())
                    pk = tuple(cr_pakad.split())
                    allowed = frozenset(s.replace(".", "").replace("'", "") for s in (*ar, *av, *pk))
                    key = cr_name.strip().lower().replace(" ", "_")
                    rd = RagaDefinition(
                        key=key, name=cr_name.strip(), thaat=cr_thaat, jati=cr_jati,
                        time_of_day=cr_time, vadi=cr_vadi.strip(), samvadi=cr_samvadi.strip(),
                        allowed_swaras=allowed, varjit_swaras=ALL_SWARAS - allowed,
                        nyasa_swaras=frozenset({"S", cr_vadi.strip(), cr_samvadi.strip()}),
                        aroha=ar, avaroha=av, pakad=pk,
                        characteristic_phrases=(pk,), forbidden_bigrams=frozenset(),
                        kan_hints={}, ornament_notes=cr_notes,
                    )
                    p = save_custom_raga(rd)
                    st.success(f"Saved custom raga **{rd.name}** to `{p.name}`!")
                except Exception as exc:
                    st.error(f"Could not save raga: {exc}")

    with c_t:
        st.subheader("Add / Edit Custom Taal")
        with st.form("custom_taal_form"):
            ct_name = st.text_input("Taal Name", value="My Custom Taal")
            ct_vib = st.text_input("Vibhags (comma-separated, e.g. 3,2,2)", value="3,2,2")
            ct_tali = st.text_input("Tali matras (comma-separated)", value="1,4,6")
            ct_khali = st.text_input("Khali matras (comma-separated, optional)", value="")
            ct_bols = st.text_input("Theka bols (space-separated)", value="Dha Din Na Dha Na Tin Na")
            ct_bpm = st.number_input("Default BPM", min_value=40.0, max_value=220.0, value=100.0)
            if st.form_submit_button("Save Custom Taal"):
                try:
                    vibs = tuple(int(x.strip()) for x in ct_vib.split(",") if x.strip())
                    bols = tuple(ct_bols.split())
                    n_m = sum(vibs)
                    talis = frozenset(int(x.strip()) for x in ct_tali.split(",") if x.strip())
                    khalis = frozenset(int(x.strip()) for x in ct_khali.split(",") if x.strip())
                    bayan = tuple(0.0 if m in khalis else 0.8 for m in range(1, n_m + 1))
                    key = ct_name.strip().lower().replace(" ", "_")
                    td = TaalDefinition(
                        key=key, name=ct_name.strip(), num_matras=n_m, vibhags=vibs,
                        sam_matra=1, tali_matras=talis, khali_matras=khalis,
                        theka_bols=bols, bayan_pattern=bayan, default_bpm=float(ct_bpm),
                    )
                    p = save_custom_taal(td)
                    st.success(f"Saved custom taal **{td.name}** ({n_m} matras) to `{p.name}`!")
                except Exception as exc:
                    st.error(f"Could not save taal: {exc}")

# --- Tab 5: Audit Reports ---
with tab_health:
    audit_p = ROOT / "docs" / "SYSTEM_AUDIT.md"
    if audit_p.exists():
        st.markdown(audit_p.read_text(encoding="utf-8"))
    else:
        st.info("No audit report found.")
