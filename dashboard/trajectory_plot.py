"""Matplotlib visualization for continuous pitch trajectories and detected ornaments."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from music.ornaments import OrnamentEvent
from music.swara import SWARA_DEFINITIONS, format_saptak_symbol
from pitch.trajectory import TrajectoryPoint

_ORNAMENT_COLORS = {
    "meend": "#38bdf8",
    "kan": "#f59e0b",
    "gamak": "#ef4444",
    "andolan": "#a855f7",
    "vibrato": "#22c55e",
}


def save_trajectory_plot(
    points: list[TrajectoryPoint],
    ornaments: list[OrnamentEvent],
    output_path: str | Path,
    title: str = "Continuous Vocal Pitch Trajectory & Ornaments",
    tuning: str = "just",
    sa_hz: Optional[float] = None,
) -> Path:
    """Save an annotated PNG plot showing raw vs smoothed pitch and ornament spans."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    times = np.array([p.timestamp_s for p in points], dtype=np.float64)
    raw_c = np.array(
        [
            p.raw_cents_from_sa if (p.voiced and p.raw_cents_from_sa is not None) else np.nan
            for p in points
        ],
        dtype=np.float64,
    )
    smooth_c = np.array(
        [
            p.smoothed_cents_from_sa
            if (p.voiced and p.smoothed_cents_from_sa is not None)
            else np.nan
            for p in points
        ],
        dtype=np.float64,
    )

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")

    finite = smooth_c[np.isfinite(smooth_c)]
    if finite.size > 0:
        y_lo = float(np.floor((np.min(finite) - 100.0) / 100.0) * 100.0)
        y_hi = float(np.ceil((np.max(finite) + 100.0) / 100.0) * 100.0)
        # Draw Hindustani swara horizontal reference lines
        tick_pos: list[float] = []
        tick_lbl: list[str] = []
        for saptak in range(-2, 3):
            for sym, _, et_c, ji_c in SWARA_DEFINITIONS:
                c = saptak * 1200.0 + (ji_c if tuning == "just" else et_c)
                if y_lo <= c <= y_hi:
                    is_sa_pa = sym in ("S", "P")
                    ax.axhline(
                        c,
                        color="#475569" if is_sa_pa else "#1f2937",
                        linestyle="-" if is_sa_pa else ":",
                        linewidth=0.9 if is_sa_pa else 0.7,
                        zorder=1,
                    )
                    tick_pos.append(c)
                    tick_lbl.append(format_saptak_symbol(sym, saptak))
        ax.set_yticks(tick_pos)
        ax.set_yticklabels(tick_lbl, color="#cbd5e1", fontsize=8.5)
        ax.set_ylim(y_lo, y_hi)

    # Shaded ornament regions
    seen_labels: set[str] = set()
    for ev in ornaments:
        color = _ORNAMENT_COLORS.get(ev.kind, "#94a3b8")
        label = ev.kind.capitalize() if ev.kind not in seen_labels else None
        seen_labels.add(ev.kind)
        ax.axvspan(ev.start_s, ev.end_s, color=color, alpha=0.18, zorder=2, label=label)
        ax.text(
            0.5 * (ev.start_s + ev.end_s),
            ev.peak_cents + 28.0,
            ev.kind.upper(),
            color=color,
            fontsize=7.2,
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.plot(times, raw_c, color="#94a3b8", linewidth=0.9, alpha=0.55, label="Raw YIN F0", zorder=3)
    ax.plot(
        times,
        smooth_c,
        color="#22d3ee",
        linewidth=1.8,
        label="Smoothed (One-Euro)",
        zorder=4,
    )

    subtitle = f" (Sa = {sa_hz:.2f} Hz, tuning={tuning})" if sa_hz else ""
    ax.set_title(title + subtitle, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Time (s)", color="#cbd5e1", fontsize=9.5)
    ax.set_ylabel("Swara / Cents relative to Sa", color="#cbd5e1", fontsize=9.5)
    ax.tick_params(axis="x", colors="#cbd5e1", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    fig.tight_layout()
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
