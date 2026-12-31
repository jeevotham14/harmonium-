"""Dashboard UI module.

Phases 1-3: Live terminal monitor (`dashboard.cli_monitor`) and trajectory plots (`dashboard.trajectory_plot`).
Later phases: Streamlit control dashboard.
"""

from .cli_monitor import build_rich_renderable, format_plain_line

__all__ = ["build_rich_renderable", "format_plain_line"]
