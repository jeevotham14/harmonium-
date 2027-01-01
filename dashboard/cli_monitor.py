"""Phase 1 & 2 live terminal monitor (runs completely outside the audio callbacks)."""

from __future__ import annotations

from typing import Optional

from accompaniment.live_accompanist import LiveAccompanimentStatus
from accompaniment.phrase_detector import PhraseDetectorState
from accompaniment.realtime_runner import WorkerStats
from accompaniment.state_controller import PerformanceSnapshot
from audio.capture import DualCaptureDiagnostics
from audio.level_meter import LevelMetrics
from harmonium.output import OutputDiagnostics
from harmonium.synth import HarmoniumState
from mukhda.coordinator import CoordinatorSnapshot
from music.ornaments import OrnamentEvent
from music.swara import SwaraReading, hz_to_western_note
from music.tonic_detector import TonicEstimate
from pitch.base import PitchEstimate
from pitch.pipeline import LatencyStats
from pitch.trajectory import PitchTrajectoryBuffer
from rhythm.taal_tracker import TaalState, TaalTracker
from rhythm.tabla_monitor import TablaMonitorSnapshot
from tihai.scheduler import TihaiSchedulerState

try:
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
except Exception:  # pragma: no cover
    Panel = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    Text = None  # type: ignore[assignment]


def _ascii_bar(fraction: float, width: int = 24) -> str:
    clamped = max(0.0, min(1.0, fraction))
    filled = int(round(clamped * width))
    return "#" * filled + "-" * (width - filled)


def _deviation_meter(dev_cents: float, width: int = 21) -> str:
    """Render a centered cent-deviation gauge spanning [-50, +50] cents."""
    half = width // 2
    clamped = max(-50.0, min(50.0, dev_cents))
    pos = half + int(round((clamped / 50.0) * half))
    chars = ["-"] * width
    chars[half] = "|"
    chars[pos] = "O"
    return "[" + "".join(chars) + "]"


def _dbfs_to_fraction(dbfs: float, floor_db: float = -60.0) -> float:
    if dbfs <= floor_db:
        return 0.0
    if dbfs >= 0.0:
        return 1.0
    return (dbfs - floor_db) / (0.0 - floor_db)


def format_plain_line(
    elapsed_s: float,
    pitch: Optional[PitchEstimate],
    singer_level: Optional[LevelMetrics],
    tabla: Optional[TablaMonitorSnapshot],
    diag: DualCaptureDiagnostics,
    latency: LatencyStats,
    tonic: Optional[TonicEstimate] = None,
    swara: Optional[SwaraReading] = None,
) -> str:
    if pitch is not None and pitch.voiced:
        f0_str = f"{pitch.f0_hz:7.2f} Hz"
        conf_str = f"{pitch.confidence * 100:5.1f}%"
        voice_str = "VOICED  "
    elif pitch is not None:
        f0_str = "   ---  Hz"
        conf_str = f"{pitch.confidence * 100:5.1f}%"
        voice_str = "UNVOICED"
    else:
        f0_str = "   ---  Hz"
        conf_str = "  ---%"
        voice_str = "WAITING "

    if tonic is not None and tonic.sa_hz is not None:
        sa_part = f"Sa={tonic.sa_hz:6.2f}({tonic.note_label}/{tonic.source})"
    elif tonic is not None:
        sa_part = f"Sa=calibrating({tonic.voiced_samples})"
    else:
        sa_part = "Sa=---"

    if swara is not None and pitch is not None and pitch.voiced:
        swara_part = f"swara={swara.display_symbol:>3} ({swara.deviation_cents:+5.1f}c)"
    else:
        swara_part = "swara=---"

    s_db = f"{singer_level.rms_dbfs:6.1f} dBFS" if singer_level else "   --- dBFS"
    if diag.tabla.enabled and tabla is not None:
        t_db = f"{tabla.level.rms_dbfs:6.1f} dBFS"
        t_state = "CLIP!" if tabla.level.clipped else ("ACTIVE" if tabla.level.is_active else "quiet ")
        t_part = f"tabla={t_db}[{t_state}]"
    elif diag.tabla.enabled:
        t_part = "tabla=waiting"
    else:
        t_part = "tabla=OFF"

    overruns = diag.singer.buffer_stats.overrun_count + diag.tabla.buffer_stats.overrun_count
    return (
        f"[{elapsed_s:6.1f}s] {voice_str} F0={f0_str} conf={conf_str} | "
        f"{sa_part} {swara_part} | s={s_db} {t_part} | "
        f"dsp={latency.dsp_last_ms:4.2f}ms ovr={overruns}"
    )


def build_rich_renderable(
    elapsed_s: float,
    pitch: Optional[PitchEstimate],
    singer_level: Optional[LevelMetrics],
    tabla: Optional[TablaMonitorSnapshot],
    diag: DualCaptureDiagnostics,
    latency: LatencyStats,
    tonic: Optional[TonicEstimate] = None,
    swara: Optional[SwaraReading] = None,
    trajectory: Optional[PitchTrajectoryBuffer] = None,
    ornaments: Optional[list[OrnamentEvent]] = None,
    harmonium_state: Optional[HarmoniumState] = None,
    output_diag: Optional[OutputDiagnostics] = None,
    phrase_state: Optional[PhraseDetectorState] = None,
    perf_state: Optional[PerformanceSnapshot] = None,
    taal_tracker: Optional[TaalTracker] = None,
    tihai_state: Optional[TihaiSchedulerState] = None,
    mukhda_state: Optional[CoordinatorSnapshot] = None,
    live_accomp: Optional[LiveAccompanimentStatus] = None,
    worker_stats: Optional[WorkerStats] = None,
):
    """Build a flicker-free Rich layout table for live simultaneous accompaniment."""
    if Table is None or Panel is None or Text is None:
        return format_plain_line(
            elapsed_s, pitch, singer_level, tabla, diag, latency, tonic=tonic, swara=swara
        )

    table = Table(expand=True, show_header=True, header_style="bold cyan")
    table.add_column("Subsystem", style="bold", width=22)
    table.add_column("Status / Live Reading")

    drift_str = (
        f" | Stream delta: {diag.sample_drift_ms:+.1f} ms"
        if diag.sample_drift_ms is not None
        else ""
    )
    table.add_row(
        "Capture Topology",
        f"mode={diag.mode.upper()} | {diag.sample_rate} Hz | block={diag.block_size} "
        f"({diag.block_size / diag.sample_rate * 1000:.1f} ms) | elapsed={elapsed_s:.1f}s{drift_str}",
    )

    # Vocal pitch readout (raw continuous F0 — NOT quantized, NEVER locked to any note)
    if pitch is None:
        pitch_text = Text("Waiting for first vocal frame...", style="dim")
    elif pitch.voiced:
        bar = _ascii_bar(pitch.confidence, width=16)
        wn, woff = hz_to_western_note(pitch.f0_hz)
        pitch_text = Text()
        pitch_text.append("VOICED   ", style="bold green")
        pitch_text.append(f"raw F0 = {pitch.f0_hz:7.2f} Hz ", style="bold white")
        pitch_text.append(f"({wn} {woff:+4.1f}c)", style="bold cyan")
        pitch_text.append(f" | [{bar}] {pitch.confidence * 100:5.1f}% ", style="white")
        pitch_text.append(f"(RMS={pitch.rms_dbfs:.1f} dBFS)", style="dim")
    else:
        status_lbl = "SILENCE  " if pitch.rms_dbfs < -48.0 else ("LOW_CONF " if pitch.confidence >= 0.25 else "UNVOICED ")
        bar = _ascii_bar(pitch.confidence, width=16)
        pitch_text = Text()
        pitch_text.append(status_lbl, style="yellow")
        pitch_text.append("raw F0 =    ---  Hz ", style="dim")
        pitch_text.append(f"           | [{bar}] {pitch.confidence * 100:5.1f}% ", style="dim")
        pitch_text.append(f"(RMS={pitch.rms_dbfs:.1f} dBFS)", style="dim")
    table.add_row("Vocal Pitch (YIN)", pitch_text)

    # Tonic (Sa) readout
    if tonic is None or tonic.sa_hz is None:
        seen = tonic.voiced_samples if tonic is not None else 0
        tonic_text = Text(
            f"CALIBRATING  (sing sustained Sa/alap to lock tonic; {seen} voiced frames seen)",
            style="yellow",
        )
    else:
        src_style = "bold cyan" if tonic.source == "manual" else ("bold green" if tonic.confidence >= 0.65 else "yellow")
        bar = _ascii_bar(tonic.confidence, width=16)
        tonic_text = Text()
        tonic_text.append(f"{tonic.source.upper():<7} ", style=src_style)
        tonic_text.append(f"Sa = {tonic.sa_hz:6.2f} Hz", style="bold white")
        tonic_text.append(f" (~{tonic.note_label} {tonic.note_cents_off:+.1f}c)")
        tonic_text.append(f"  |  [{bar}] {tonic.confidence * 100:5.1f}%", style="dim")
        if tonic.source == "auto" and len(tonic.top_candidates) > 1:
            alts = ", ".join(
                f"{c.note_label} {c.hz:.1f}Hz ({c.score * 100:.0f}%)"
                for c in tonic.top_candidates[1:3]
            )
            tonic_text.append(f"\nOther candidates: {alts}", style="dim")
    table.add_row("Tonic (Sa)", tonic_text)

    # Hindustani swara mapping (continuous deviation preserved)
    if swara is None or pitch is None or not pitch.voiced:
        swara_text = Text("Waiting for voiced pitch and tonic...", style="dim")
    else:
        gauge = _deviation_meter(swara.deviation_cents, width=21)
        dev_style = (
            "bold green"
            if abs(swara.deviation_cents) <= 15.0
            else ("yellow" if abs(swara.deviation_cents) <= 30.0 else "magenta")
        )
        swara_text = Text()
        swara_text.append(f"{swara.display_symbol:>3}  ", style="bold cyan")
        swara_text.append(f"{swara.swara_name:<22}", style="bold white")
        swara_text.append(f" | {swara.saptak_name:<7} | ")
        swara_text.append(f"{gauge} {swara.deviation_cents:+5.1f}c", style=dev_style)
        swara_text.append(
            f"\nContinuous: {swara.cents_from_sa:+7.1f}c from Sa | "
            f"ratio={swara.ratio_to_sa:.4f} | tuning={swara.tuning}",
            style="dim",
        )
    table.add_row("Swara Estimate", swara_text)

    # Continuous pitch trajectory (ASCII contour)
    if trajectory is not None:
        contour = trajectory.render_ascii_trajectory(duration_s=2.5, width=56, height=6)
        table.add_row("Pitch Trajectory", Text(contour, style="cyan"))

    # Recent ornament detections
    if ornaments:
        lines = [f"[{ev.kind.upper():<7}] {ev.description}" for ev in ornaments[-3:]]
        table.add_row("Ornaments (Live)", Text("\n".join(lines), style="magenta"))
    elif trajectory is not None:
        table.add_row("Ornaments (Live)", Text("Listening for meend / kan / gamak / andolan / vibrato...", style="dim"))

    # Singer mic status
    s_diag = diag.singer
    if singer_level is not None:
        s_bar = _ascii_bar(_dbfs_to_fraction(singer_level.rms_dbfs), width=18)
        s_clip = " [CLIP!]" if singer_level.clipped else ""
        s_text = Text()
        s_text.append(
            f"[{s_bar}] RMS {singer_level.rms_dbfs:6.1f} dBFS | "
            f"Peak {singer_level.peak_dbfs:6.1f} dBFS{s_clip}\n",
            style="red" if singer_level.clipped else "white",
        )
        s_text.append(
            f"Device [{s_diag.device_index}] {s_diag.device_name} (ch {s_diag.channel}) | "
            f"cb={s_diag.callback_count} | PA_ovr={s_diag.status_overflows} | "
            f"buf_ovr={s_diag.buffer_stats.overrun_count} | clips={singer_level.clip_count}",
            style="dim",
        )
    else:
        s_text = Text(f"Device [{s_diag.device_index}] {s_diag.device_name} (ch {s_diag.channel}) - waiting", style="dim")
    table.add_row("Singer Mic (Ch 1)", s_text)

    # Tabla mic status (independent level monitor)
    t_diag = diag.tabla
    if not t_diag.enabled:
        t_text = Text("Disabled (--singer-only mode). Pass --tabla-device or use stereo input.", style="dim")
    elif tabla is not None:
        lv = tabla.level
        t_bar = _ascii_bar(_dbfs_to_fraction(lv.rms_dbfs), width=18)
        state = "CLIP!" if lv.clipped else ("ACTIVE" if lv.is_active else "quiet")
        state_style = "bold red" if lv.clipped else ("bold green" if lv.is_active else "dim")
        t_text = Text()
        t_text.append(f"[{t_bar}] RMS {lv.rms_dbfs:6.1f} dBFS | Hold {lv.peak_hold_dbfs:6.1f} dBFS | ")
        t_text.append(state, style=state_style)
        t_text.append(f" | Floor {lv.noise_floor_dbfs:5.1f} dB | Spikes {tabla.spike_count}\n")
        t_text.append(
            f"Device [{t_diag.device_index}] {t_diag.device_name} (ch {t_diag.channel}) | "
            f"cb={t_diag.callback_count} | PA_ovr={t_diag.status_overflows} | "
            f"buf_ovr={t_diag.buffer_stats.overrun_count} | clips={lv.clip_count}",
            style="dim",
        )
    else:
        t_text = Text(f"Device [{t_diag.device_index}] {t_diag.device_name} (ch {t_diag.channel}) - waiting", style="dim")
    table.add_row("Tabla Mic (Ch 2)", t_text)

    # Real-time Taal / Sam / Tali / Khali tracker (Phase 7)
    if taal_tracker is not None:
        ts: TaalState = taal_tracker.current
        if not ts.locked or ts.estimated_bpm is None:
            taal_text = Text(
                f"{ts.taal_name} | CALIBRATING tempo from live tabla strokes ({ts.stroke_count} strokes seen)",
                style="yellow",
            )
        else:
            mk_style = "bold red" if ts.marker == "SAM" else ("bold yellow" if ts.marker == "KHALI" else ("bold green" if ts.marker == "TALI" else "white"))
            mk_tag = f" [{ts.marker}]" if ts.marker else ""
            taal_text = Text()
            taal_text.append(f"{ts.taal_name} | {ts.estimated_bpm:5.1f} BPM ", style="bold white")
            taal_text.append(f"| Matra {ts.current_matra:>2}/{ts.num_matras}{mk_tag}", style=mk_style)
            taal_text.append(
                f" ({ts.expected_bol}) | Next Sam: {ts.matras_until_sam} beats "
                f"({ts.time_to_next_sam_s or 0.0:.1f}s) | Sam conf: {ts.sam_confidence * 100:.0f}%\n"
            )
            taal_text.append(taal_tracker.format_matra_grid(), style="cyan")
        table.add_row("Taal & Rhythm", taal_text)

    # Tihai scheduler status (Phase 8)
    if tihai_state is not None:
        st_colors = {
            "IDLE": "dim",
            "SCHEDULED": "cyan",
            "PLAYING": "bold magenta",
            "ADAPTED": "bold yellow",
            "COMPLETED": "bold green",
            "CANCELLED": "red",
        }
        th_text = Text()
        th_text.append(f"{tihai_state.status:<10}", style=st_colors.get(tihai_state.status, "white"))
        if tihai_state.plan is not None:
            th_text.append(
                f" | {tihai_state.plan.format_notation()} | "
                f"{tihai_state.notes_emitted}/{tihai_state.total_notes} notes"
            )
            if tihai_state.adapt_count:
                th_text.append(f" | adapted={tihai_state.adapt_count}")
            if tihai_state.cancel_reason:
                th_text.append(f" ({tihai_state.cancel_reason})", style="dim")
        table.add_row("Tihai Status", th_text)

    # Mukhda recognition & full-flow coordinator (Phase 9)
    if mukhda_state is not None:
        m_colors = {
            "LISTENING": "dim",
            "MUKHDA_DETECTED": "bold green",
            "VOCAL_PAUSE": "yellow",
            "AI_IMPROVISING": "bold magenta",
            "AI_TIHAI": "bold cyan",
            "SAM_LANDING": "bold red",
            "SINGER_MUKHDA_RESUME": "bold green",
        }
        mk_text = Text()
        mk_text.append(f"{mukhda_state.stage:<20} ", style=m_colors.get(mukhda_state.stage, "white"))
        mk_text.append(
            f"| cycles={mukhda_state.cycles_completed} | overlap={mukhda_state.last_overlap_ms:.1f}ms\n"
        )
        mk_text.append(f"Mukhda: {mukhda_state.mukhda_summary}", style="dim")
        if mukhda_state.reentry is not None and mukhda_state.reentry.expected_reentry_in_s is not None:
            mk_text.append(
                f" | re-entry in {mukhda_state.reentry.expected_reentry_in_s:.1f}s "
                f"({mukhda_state.reentry.strategy})",
                style="dim",
            )
        table.add_row("Mukhda / Flow", mk_text)

    # Performance-state controller (Phase 5)
    if perf_state is not None:
        s_colors = {
            "IDLE": "dim",
            "SINGER_ACTIVE": "bold green",
            "BREATH_PAUSE": "yellow",
            "PHRASE_END": "cyan",
            "AI_ACCOMPANYING": "bold magenta",
            "SINGER_REENTRY": "bold yellow",
        }
        p_text = Text()
        p_text.append(f"{perf_state.state:<16} ", style=s_colors.get(perf_state.state, "white"))
        p_text.append(
            f"| improvise={'YES' if perf_state.can_improvise else 'no '} | "
            f"silence={perf_state.silence_duration_s:.2f}s | "
            f"reentry_prob={perf_state.reentry_probability * 100:.0f}%"
        )
        if perf_state.estimated_reentry_in_s is not None:
            p_text.append(f" (est {perf_state.estimated_reentry_in_s:.1f}s)")
        elif perf_state.ai_start_ready_in_s is not None:
            p_text.append(f" (AI ready in {perf_state.ai_start_ready_in_s:.2f}s)")
        if perf_state.active_swaras:
            seq = " ".join(perf_state.active_swaras[-12:])
            p_text.append(f"\nPhrase: {seq}", style="dim")
        elif perf_state.last_phrase is not None:
            lp = perf_state.last_phrase
            seq = " ".join(lp.swara_sequence[-12:])
            nyasa = "nyasa" if lp.ended_on_nyasa else "unresolved"
            p_text.append(f"\nLast #{lp.phrase_id}: {seq} ({lp.duration_s:.2f}s, {nyasa})", style="dim")
        table.add_row("Performance State", p_text)
    elif phrase_state is not None:
        v_style = (
            "bold green" if phrase_state.vocalist_state == "singing"
            else ("yellow" if phrase_state.vocalist_state == "breathing" else "bold cyan")
        )
        r_style = "bold magenta" if phrase_state.harmonium_role == "handoff_ready" else "white"
        p_text = Text()
        p_text.append(f"{phrase_state.vocalist_state.upper():<9} ", style=v_style)
        p_text.append(f"| Role: {phrase_state.harmonium_role:<13} ", style=r_style)
        p_text.append(
            f"| Pause: {phrase_state.pause_kind} ({phrase_state.silence_duration_s:.2f}s) | "
            f"Handoff conf: {phrase_state.handoff_confidence * 100:.0f}%"
        )
        if phrase_state.active_swara_sequence:
            seq = " ".join(phrase_state.active_swara_sequence[-12:])
            p_text.append(f"\nPhrase: {seq} ({phrase_state.active_phrase_duration_s:.2f}s)", style="dim")
        elif phrase_state.last_phrase is not None:
            lp = phrase_state.last_phrase
            seq = " ".join(lp.swara_sequence[-12:])
            nyasa = "nyasa" if lp.ended_on_nyasa else "unresolved"
            p_text.append(f"\nLast #{lp.phrase_id}: {seq} ({lp.duration_s:.2f}s, {nyasa})", style="dim")
        table.add_row("Vocalist / Phrase", p_text)

    # Harmonium output status
    if live_accomp is not None:
        m_lbl = (
            "REAL KEYS    "
            if live_accomp.mode == "real_keys"
            else ("MELODY FOLLOW" if live_accomp.mode == "melody_following" else "LIVE SATHI   ")
        )
        a_style = "bold green" if live_accomp.active else "dim"
        la_text = Text()
        la_text.append(f"{m_lbl} ", style=a_style)
        la_text.append(
            f"| action={live_accomp.action} | dir={live_accomp.melodic_direction} | "
            f"lead={live_accomp.lead_note_hz:6.2f} Hz"
        )
        if live_accomp.support_swara:
            la_text.append(f" | support={live_accomp.support_swara}", style="cyan")
        la_text.append(
            f" | drone={'ON' if live_accomp.drone_active else 'off'} | taal={live_accomp.taal_accent}",
            style="dim",
        )
        if worker_stats is not None:
            la_text.append(
                f"\nWorker thread: loop avg={worker_stats.loop_mean_ms:.2f}ms | "
                f"p95={worker_stats.loop_p95_ms:.2f}ms | max={worker_stats.loop_max_ms:.2f}ms",
                style="dim",
            )
            if worker_stats.last_error:
                la_text.append(f"\nWorker ERROR: {worker_stats.last_error}", style="bold red")
        table.add_row("Live Accompaniment", la_text)

    if harmonium_state is None or output_diag is None or not output_diag.enabled:
        h_text = Text("Off (pass --play-harmonium to enable live continuous following)", style="dim")
    else:
        st_lbl = "FOLLOWING" if harmonium_state.continuous_gate else ("DECAY" if harmonium_state.active_voices > 0 else "SILENT")
        st_style = "bold green" if harmonium_state.continuous_gate else ("yellow" if harmonium_state.active_voices > 0 else "dim")
        h_text = Text()
        h_text.append(f"{st_lbl:<9} ", style=st_style)
        h_text.append(
            f"freq={harmonium_state.current_freq_hz:6.2f} Hz | reg={harmonium_state.register} | "
            f"vol={harmonium_state.volume * 100:.0f}% | timbre={harmonium_state.timbre * 100:.0f}%\n"
        )
        h_text.append(
            f"Out [{output_diag.device_index}] {output_diag.device_name} | "
            f"lat={output_diag.reported_latency_ms:.1f} ms | "
            f"render={output_diag.render_mean_ms:.2f}/{output_diag.render_p95_ms:.2f} ms | "
            f"PA_underrun={output_diag.status_underflows}",
            style="dim",
        )
    table.add_row("Harmonium Output", h_text)

    # Honest latency breakdown
    est_total_ms = (
        s_diag.reported_latency_ms + latency.queue_wait_ms + latency.dsp_mean_ms + latency.window_group_delay_ms
    )
    lat_text = (
        f"DSP compute: last={latency.dsp_last_ms:.2f} ms | avg={latency.dsp_mean_ms:.2f} ms | "
        f"p95={latency.dsp_p95_ms:.2f} ms | max={latency.dsp_max_ms:.2f} ms\n"
        f"Queue wait: {latency.queue_wait_ms:.2f} ms | "
        f"PortAudio input: {s_diag.reported_latency_ms:.1f} ms | "
        f"Window half-len: {latency.window_group_delay_ms:.1f} ms "
        f"(est. capture-to-F0 ~ {est_total_ms:.1f} ms)\n"
        f"Frames: {latency.frames_processed} processed, {latency.voiced_frames} voiced"
    )
    table.add_row("Latency Breakdown", Text(lat_text))

    return Panel(
        table,
        title="AI Hindustani Classical Harmonium Accompanist - Phases 1-9 Monitor",
        subtitle="Dual capture + F0/Sa/swara + ornaments + phrases + raga + Teentaal + tihai + mukhda + harmonium",
        border_style="cyan",
    )
