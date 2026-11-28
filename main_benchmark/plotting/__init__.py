"""Standalone PNG chart generation package for kansho main_benchmark suites."""

from .style import apply_style, COLORS, DEFAULT_DPI
from .report_updater import upsert_plots_section

__all__ = [
    "apply_style",
    "COLORS",
    "DEFAULT_DPI",
    "upsert_plots_section",
]
