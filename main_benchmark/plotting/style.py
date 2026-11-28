"""Shared publication-grade visual style and helpers for main_benchmark plots."""

from __future__ import annotations

import os
from typing import Iterable, Optional

import matplotlib
matplotlib.use("Agg")  # Headless backend for reproducible PNG generation

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


DEFAULT_DPI = 220

# Colorblind-safe Okabe-Ito / Tol-inspired semantic palette
COLORS = {
    # Core engines & Kansho tiers
    "kansho_high": "#0072B2",     # Deep blue
    "kansho_t8": "#009E73",       # Teal / bluish green
    "kansho_t4": "#56B4E9",       # Sky blue
    "q16": "#E69F00",             # Amber / orange
    "float32": "#0072B2",         # Deep blue
    "river": "#CC79A7",           # Reddish purple
    "sklearn": "#595959",         # Slate gray

    # Federated strategies
    "central": "#1E293B",         # Dark charcoal
    "local": "#D55E00",           # Vermilion
    "fed_forest_topm": "#0072B2", # Deep blue
    "fed_forest_rr": "#56B4E9",   # Sky blue
    "fed_vfdt_quorum": "#009E73", # Teal
    "fed_vfdt_majority": "#66C2A5",
    "fed_vfdt_merit": "#A6D854",
    "fed_vfdt_merge": "#E69F00",  # Amber

    # RAM decomposition & reference lines
    "ram_model": "#0072B2",
    "ram_comm": "#E69F00",
    "budget_1mb": "#B91C1C",
    "budget_100kb": "#DC2626",
    "budget_64kb": "#9333EA",
    "grid": "#E2E8F0",
    "muted": "#64748B",
    "positive": "#009E73",
    "negative": "#D55E00",
}

DATASET_SHORT_NAMES = {
    "sea": "SEA",
    "electricity": "Electricity",
    "covertype": "Covertype",
    "airlines": "Airlines",
    "friedman": "Friedman #1",
    "bikes": "Bikes",
    "appliances_energy": "Appliances",
    "nyc_taxi": "NYC Taxi",
}

CLASSIF_IDS = ["sea", "electricity", "covertype", "airlines"]
REGRESS_IDS = ["friedman", "bikes", "appliances_energy", "nyc_taxi"]
ALL_DATASET_IDS = CLASSIF_IDS + REGRESS_IDS


def dataset_short_name(ds_id: str) -> str:
    return DATASET_SHORT_NAMES.get(ds_id, ds_id)


def apply_style(dpi: int = DEFAULT_DPI) -> None:
    """Apply unified academic light theme (solid white background for GitHub Light/Dark)."""
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.18,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 10.0,
        "axes.labelsize": 9.5,
        "axes.labelweight": "normal",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": COLORS["grid"],
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.85,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.94,
        "legend.fontsize": 8.4,
        "figure.titlesize": 13.0,
        "figure.titleweight": "bold",
    })


def save_fig(fig: plt.Figure, path: str, dpi: int = DEFAULT_DPI) -> str:
    """Save figure to disk, creating parent directories, and close it cleanly."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return path


def format_kb(kb: float) -> str:
    if kb >= 1024.0:
        return f"{kb / 1024.0:.1f} MB"
    if kb >= 100.0:
        return f"{kb:.0f} KB"
    return f"{kb:.1f} KB"


def format_us(us: float) -> str:
    if us >= 1000.0:
        return f"{us / 1000.0:.2f} ms"
    if us >= 10.0:
        return f"{us:.1f} µs"
    return f"{us:.2f} µs"


def format_bytes_short(b: float) -> str:
    if b >= 1024.0:
        return f"{b / 1024.0:.1f} KB"
    return f"{b:.0f} B"


def add_ram_budget_lines(
    ax: plt.Axes,
    axis: str = "y",
    show_1mb: bool = True,
    show_100kb: bool = True,
    show_64kb: bool = True,
    label_pos: float = 0.99,
) -> None:
    """Draw horizontal or vertical MCU SRAM budget reference lines (in KB)."""
    specs = []
    if show_1mb:
        specs.append((1024.0, "1 MB (Kansho Cap)", COLORS["budget_1mb"], "--"))
    if show_100kb:
        specs.append((100.0, "100 KB (ESP32)", COLORS["budget_100kb"], ":"))
    if show_64kb:
        specs.append((64.0, "64 KB (Cortex-M3)", COLORS["budget_64kb"], "-."))

    for val, lbl, color, ls in specs:
        if axis == "y":
            ax.axhline(val, color=color, linestyle=ls, linewidth=1.2, alpha=0.85, zorder=4)
            is_64 = (abs(val - 64.0) < 1e-6) and show_100kb
            y_pos = val * 0.88 if is_64 else val * 1.09
            va = "top" if is_64 else "bottom"
            ax.text(
                label_pos,
                y_pos,
                lbl,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va=va,
                fontsize=7.6,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
            )
        else:
            ax.axvline(val, color=color, linestyle=ls, linewidth=1.1, alpha=0.8, zorder=4)
            ax.text(
                val * 1.06,
                label_pos,
                lbl,
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize=7.0,
                fontweight="bold",
                color=color,
                rotation=90,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.75),
            )


def set_log_kb_formatter(ax: plt.Axes, axis: str = "y") -> None:
    ticks = [1.0, 10.0, 100.0, 1024.0, 10240.0, 102400.0]
    labels_map = {
        1.0: "1 KB",
        10.0: "10 KB",
        100.0: "100 KB",
        1024.0: "1 MB",
        10240.0: "10 MB",
        102400.0: "100 MB",
    }

    def _fmt(val: float, _pos: int) -> str:
        for k, s in labels_map.items():
            if abs(val - k) / k < 0.05:
                return s
        if val >= 1024.0:
            mb = val / 1024.0
            return f"{mb:.0f} MB" if abs(mb - round(mb)) < 0.08 else f"{mb:.1f} MB"
        return f"{val:.0f} KB" if val >= 1.0 else f"{val:.1f} KB"

    locator = mticker.FixedLocator(ticks)
    formatter = mticker.FuncFormatter(_fmt)
    if axis == "y":
        ax.yaxis.set_major_locator(locator)
        ax.yaxis.set_major_formatter(formatter)
    else:
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)


def style_legend_top(fig: plt.Figure, handles: Iterable, labels: Iterable, ncol: int, y: float = 0.94) -> None:
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=True,
        edgecolor="#CBD5E1",
        facecolor="#FFFFFF",
        fontsize=8.6,
        columnspacing=1.2,
        handletextpad=0.5,
    )
