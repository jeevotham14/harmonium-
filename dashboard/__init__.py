"""Dashboard UI module.

Phase 1: Live terminal monitor (`dashboard.cli_monitor`).
Later phases: Streamlit control dashboard with live pitch trajectory plots.
"""

from .cli_monitor import build_rich_renderable, format_plain_line

__all__ = ["build_rich_renderable", "format_plain_line"]
