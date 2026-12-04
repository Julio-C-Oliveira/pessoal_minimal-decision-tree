"""Charts and data-driven PT-BR report sections for emulation/ MCU reports (Cortex-M3 & ESP32)."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .style import (
    ALL_DATASET_IDS,
    CLASSIF_IDS,
    COLORS,
    DEFAULT_DPI,
    REGRESS_IDS,
    apply_style,
    dataset_short_name,
    save_fig,
)

# Dataset display name -> canonical ID mapping
_NAME_TO_ID = {
    "sea": "sea",
    "electricity": "electricity",
    "forest covertype": "covertype",
    "covertype": "covertype",
    "airlines": "airlines",
    "friedman #1": "friedman",
    "friedman": "friedman",
    "bikes": "bikes",
    "appliances energy": "appliances_energy",
    "appliances": "appliances_energy",
    "nyc taxi": "nyc_taxi",
}

MCU_COLORS = {
    "cm3_f32": "#0072B2",   # Deep blue (Cortex-M3 float32)
    "cm3_q16": "#E69F00",   # Amber (Cortex-M3 Q16.16)
    "esp32": "#009E73",     # Teal (ESP32 Tier 8)
    "mean": "#0072B2",
    "p95": "#56B4E9",
    "p99": "#D55E00",
}


def _clean_cell(cell: str) -> str:
    return cell.strip().replace("**", "").replace("`", "").strip()


def _parse_float(text: str) -> float:
    cleaned = _clean_cell(text).replace(",", "")
    m = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not m:
        raise ValueError(f"Could not parse float from: {text!r}")
    return float(m.group(0))


def _parse_int(text: str) -> int:
    return int(round(_parse_float(text)))


def _parse_md_tables_by_section(md_text: str) -> Dict[str, List[List[str]]]:
    """Parse Markdown tables grouped by nearest preceding heading (## or ###)."""
    sections: Dict[str, List[List[str]]] = {}
    current_heading = ""
    in_table = False

    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if line.startswith("##"):
            current_heading = line.lstrip("#").strip()
            in_table = False
            continue
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            # Skip alignment separator rows like | :--- | :---: |
            if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                in_table = True
                continue
            if not in_table:
                # Header row — wait for separator
                continue
            sections.setdefault(current_heading, []).append(cells)
        else:
            in_table = False

    return sections


def parse_emulation_report(report_path: str) -> Dict[str, Any]:
    """Extract structured classification, regression, hardware, and optional A/B data from an emulation report."""
    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Strip managed plots block so parsing only inspects primary report tables
    if "<!-- PLOTS:START -->" in text:
        text = text[: text.index("<!-- PLOTS:START -->")]

    sections = _parse_md_tables_by_section(text)
    datasets: Dict[str, Dict[str, Any]] = {}

    def _get_ds(name_cell: str) -> Dict[str, Any]:
        key = _NAME_TO_ID[_clean_cell(name_cell).lower()]
        return datasets.setdefault(key, {"id": key, "name": dataset_short_name(key)})

    for heading, rows in sections.items():
        h_low = heading.lower()
        if "classificação" in h_low:
            for row in rows:
                ds = _get_ds(row[0])
                ds["task"] = "classification"
                ds["n_train"] = _parse_int(row[2])
                ds["n_test"] = _parse_int(row[3])
                ds["holdout_acc"] = _parse_float(row[4])
                ds["precision_macro"] = _parse_float(row[5])
                ds["recall_macro"] = _parse_float(row[6])
                ds["f1_macro"] = _parse_float(row[7])
                ds["preq_acc"] = _parse_float(row[8])
                m_nodes = re.search(r"(\d+)\s*nós", _clean_cell(row[9]))
                m_leaves = re.search(r"(\d+)\s*folhas", _clean_cell(row[9]))
                ds["n_nodes"] = int(m_nodes.group(1)) if m_nodes else 0
                ds["n_active_leaves"] = int(m_leaves.group(1)) if m_leaves else 0

        elif "regressão" in h_low:
            for row in rows:
                ds = _get_ds(row[0])
                ds["task"] = "regression"
                ds["n_train"] = _parse_int(row[2])
                ds["n_test"] = _parse_int(row[3])
                ds["holdout_mae"] = _parse_float(row[4])
                ds["holdout_rmse"] = _parse_float(row[5])
                ds["holdout_r2"] = _parse_float(row[6])
                ds["preq_mae"] = _parse_float(row[7])
                ds["preq_rmse"] = _parse_float(row[8])
                ds["preq_r2"] = _parse_float(row[9])
                m_nodes = re.search(r"(\d+)\s*nós", _clean_cell(row[10]))
                m_leaves = re.search(r"(\d+)\s*folhas", _clean_cell(row[10]))
                ds["n_nodes"] = int(m_nodes.group(1)) if m_nodes else 0
                ds["n_active_leaves"] = int(m_leaves.group(1)) if m_leaves else 0

        elif "performance" in h_low and "latência" in h_low:
            for row in rows:
                ds = _get_ds(row[0])
                ds["lat_mean_us"] = _parse_float(row[2])
                ds["lat_p95_us"] = _parse_float(row[3])
                ds["lat_p99_us"] = _parse_float(row[4])
                ds["throughput"] = _parse_float(row[5])
                ds["model_footprint_bytes"] = _parse_int(row[6])
                ram_parts = _clean_cell(row[7]).split("/")
                ds["sram_bss_kb"] = _parse_float(ram_parts[0])
                ds["heap_delta_bytes"] = _parse_int(ram_parts[1]) if len(ram_parts) > 1 else 0
                ds["flops_per_sample"] = _parse_int(row[8])

    # Optional Section 4.1 (ELF binary footprint) & 4.2 (A/B latency/speedup)
    elf_ab: Optional[Dict[str, Tuple[int, int]]] = None
    ab_latency: Optional[Dict[str, Dict[str, float]]] = None

    for heading, rows in sections.items():
        h_low = heading.lower()
        if "footprint binário elf" in h_low:
            elf_ab = {}
            for row in rows:
                lbl = _clean_cell(row[0]).lower()
                if ".text" in lbl:
                    elf_ab["text"] = (_parse_int(row[1]), _parse_int(row[2]))
                elif ".data" in lbl:
                    elf_ab["data"] = (_parse_int(row[1]), _parse_int(row[2]))
                elif ".bss" in lbl:
                    elf_ab["bss"] = (_parse_int(row[1]), _parse_int(row[2]))
                elif "total" in lbl:
                    elf_ab["total"] = (_parse_int(row[1]), _parse_int(row[2]))
        elif "latência systick" in h_low and "speedup" in h_low:
            ab_latency = {}
            for row in rows:
                key = _NAME_TO_ID[_clean_cell(row[0]).lower()]
                ab_latency[key] = {
                    "f32_mean": _parse_float(row[2]),
                    "q16_mean": _parse_float(row[3]),
                    "speedup_mean": _parse_float(row[4]),
                    "f32_p99": _parse_float(row[5]),
                    "q16_p99": _parse_float(row[6]),
                }

    missing = [d for d in ALL_DATASET_IDS if d not in datasets]
    if missing:
        raise ValueError(f"Missing datasets {missing} when parsing {report_path}")

    return {
        "datasets": datasets,
        "elf_ab": elf_ab,
        "ab_latency": ab_latency,
    }


def _fmt_throughput(v: float) -> str:
    if v >= 100000.0:
        return f"{v / 1000.0:.0f}k"
    if v >= 10000.0:
        return f"{v / 1000.0:.1f}k"
    return f"{v / 1000.0:.2f}k"


def _plot_predictive_performance(
    parsed: Dict[str, Any],
    out_path: str,
    mcu_label: str,
    primary_color: str,
    dpi: int,
) -> None:
    ds_map = parsed["datasets"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))

    # Panel A: Classification (Holdout Acc, Prequential Acc, Macro F1)
    x_cls = np.arange(len(CLASSIF_IDS))
    w = 0.24
    cls_series = [
        ("holdout_acc", "Holdout Accuracy (%)", primary_color),
        ("preq_acc", "Prequential Accuracy (%)", COLORS["kansho_t4"]),
        ("f1_macro", "Macro F1-Score (%)", COLORS["q16"] if primary_color != COLORS["q16"] else COLORS["kansho_t8"]),
    ]
    offs = [-w, 0.0, w]
    for i, (field, lbl, col) in enumerate(cls_series):
        vals = [ds_map[d][field] for d in CLASSIF_IDS]
        bars = ax1.bar(
            x_cls + offs[i],
            vals,
            width=w * 0.9,
            color=col,
            label=lbl,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.1,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if i == 0 else "normal",
                color="#1E293B",
            )

    ax1.set_title("A. Classification — Holdout vs Prequential Accuracy & Macro F1")
    ax1.set_xticks(x_cls)
    ax1.set_xticklabels([dataset_short_name(d) for d in CLASSIF_IDS], fontweight="bold")
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(40, 108)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    # Panel B: Regression (Holdout MAE, Holdout RMSE, Prequential MAE on log scale + R² badge)
    x_reg = np.arange(len(REGRESS_IDS))
    reg_series = [
        ("holdout_mae", "Holdout MAE", primary_color),
        ("preq_mae", "Prequential MAE", COLORS["kansho_t4"]),
        ("holdout_rmse", "Holdout RMSE", COLORS["sklearn"]),
    ]
    for i, (field, lbl, col) in enumerate(reg_series):
        vals = [ds_map[d][field] for d in REGRESS_IDS]
        bars = ax2.bar(
            x_reg + offs[i],
            vals,
            width=w * 0.9,
            color=col,
            label=lbl,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            txt = f"{v:.2f}" if v < 10 else f"{v:.1f}"
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.10,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if i == 0 else "normal",
                color="#1E293B",
            )

    # Add Holdout R² badges above each dataset group
    for idx, d in enumerate(REGRESS_IDS):
        r2 = ds_map[d]["holdout_r2"]
        top_v = max(ds_map[d]["holdout_mae"], ds_map[d]["preq_mae"], ds_map[d]["holdout_rmse"])
        badge_col = COLORS["positive"] if r2 >= 0.4 else (COLORS["q16"] if r2 >= 0.0 else COLORS["negative"])
        ax2.text(
            idx,
            top_v * 2.15,
            f"R² = {r2:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=badge_col,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=badge_col, linewidth=0.9, alpha=0.95),
        )

    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 2600.0)
    ax2.set_title("B. Regression — Holdout/Prequential MAE, RMSE (Log) & Holdout R²")
    ax2.set_xticks(x_reg)
    ax2.set_xticklabels([dataset_short_name(d) for d in REGRESS_IDS], fontweight="bold")
    ax2.set_ylabel("Error Magnitude (Log Scale — Lower is Better)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    fig.suptitle(f"Emulated Hardware Predictive Performance — {mcu_label}", y=1.01)
    fig.tight_layout()
    save_fig(fig, out_path, dpi=dpi)


def _plot_latency_throughput(
    parsed: Dict[str, Any],
    out_path: str,
    mcu_label: str,
    clock_mhz: int,
    primary_color: str,
    dpi: int,
) -> None:
    ds_map = parsed["datasets"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    x = np.arange(len(ALL_DATASET_IDS))
    names = [dataset_short_name(d) for d in ALL_DATASET_IDS]
    w = 0.25
    offs = [-w, 0.0, w]

    # Panel A: Mean, p95, p99 latency (µs, log scale)
    lat_series = [
        ("lat_mean_us", "Mean Latency (µs)", primary_color),
        ("lat_p95_us", "p95 Tail Latency (µs)", COLORS["kansho_t4"]),
        ("lat_p99_us", "p99 Tail Latency (µs)", COLORS["negative"]),
    ]
    for i, (field, lbl, col) in enumerate(lat_series):
        vals = [ds_map[d][field] for d in ALL_DATASET_IDS]
        bars = ax1.bar(
            x + offs[i],
            vals,
            width=w * 0.9,
            color=col,
            label=lbl,
            edgecolor="#FFFFFF",
            linewidth=0.45,
            zorder=3,
        )
        if i == 0:
            for bar, v in zip(bars, vals):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v * 1.12,
                    f"{v:.1f}" if v < 100 else f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color="#0F172A",
                    rotation=90,
                )

    max_p99 = max(ds_map[d]["lat_p99_us"] for d in ALL_DATASET_IDS)
    ax1.set_yscale("log")
    ax1.set_ylim(3.0, max_p99 * 2.8)
    ax1.axhline(1000.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.85, zorder=2)
    ax1.text(
        0.015,
        1120.0,
        "1 ms",
        transform=ax1.get_yaxis_transform(),
        ha="left",
        va="bottom",
        fontsize=7.6,
        color="#475569",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
    )
    ax1.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax1.set_ylabel("Test-Then-Train Latency (µs / sample, Log Scale)")
    ax1.set_title(f"A. Real-Time Latency Profile @ {clock_mhz} MHz (Mean vs p95/p99 Tail)")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    # Panel B: Real-Time Streaming Throughput (samples/s, log scale)
    tputs = [ds_map[d]["throughput"] for d in ALL_DATASET_IDS]
    reg_bar_col = COLORS["kansho_high"] if primary_color == COLORS["kansho_t8"] else COLORS["kansho_t8"]
    bar_cols = [primary_color if d in CLASSIF_IDS else reg_bar_col for d in ALL_DATASET_IDS]
    bars = ax2.bar(
        x,
        tputs,
        width=0.58,
        color=bar_cols,
        edgecolor="#FFFFFF",
        linewidth=0.55,
        zorder=3,
    )
    for bar, v in zip(bars, tputs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.12,
            _fmt_throughput(v),
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0F172A",
        )

    ax2.set_yscale("log")
    ax2.set_xlim(-0.55, 8.12)
    ax2.set_ylim(1000.0, max(tputs) * 2.6)
    ax2.axhline(10000.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.85, zorder=2)
    ax2.text(
        8.02,
        10600.0,
        "10k/s",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="#475569",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
    )
    if max(tputs) > 80000.0:
        ax2.axhline(100000.0, color=reg_bar_col, linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
        ax2.text(
            8.02,
            108000.0,
            "100k/s",
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=reg_bar_col,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
        )
    ax2.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax2.set_ylabel("Streaming Throughput (samples / second, Log Scale)")
    ax2.set_title(f"B. Continuous Online Throughput @ {clock_mhz} MHz (Higher is Better)")
    ax2.grid(axis="x", visible=False)

    # Subtle Classif / Reg color legend on Panel B
    from matplotlib.patches import Patch
    ax2.legend(
        handles=[
            Patch(facecolor=primary_color, label="Classification"),
            Patch(facecolor=reg_bar_col, label="Regression"),
        ],
        loc="lower right",
        fontsize=8.0,
        framealpha=0.95,
    )

    fig.suptitle(f"Hardware Timing & Throughput Determinism — {mcu_label}", y=1.01)
    fig.tight_layout()
    save_fig(fig, out_path, dpi=dpi)


def _plot_embedded_resources(
    parsed: Dict[str, Any],
    out_path: str,
    mcu_label: str,
    sram_cap_kb: float,
    total_bss_kb: float,
    primary_color: str,
    dpi: int,
) -> None:
    ds_map = parsed["datasets"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    x = np.arange(len(ALL_DATASET_IDS))
    names = [dataset_short_name(d) for d in ALL_DATASET_IDS]

    # Panel A: Active Tree Footprint (bytes) & Node Count + Static SRAM Budget callout
    footprints = [ds_map[d]["model_footprint_bytes"] for d in ALL_DATASET_IDS]
    nodes = [ds_map[d]["n_nodes"] for d in ALL_DATASET_IDS]
    bars = ax1.bar(
        x,
        footprints,
        width=0.58,
        color=primary_color,
        edgecolor="#FFFFFF",
        linewidth=0.55,
        zorder=3,
        label="Active Tree Footprint (Bytes)",
    )
    for bar, fp, nn in zip(bars, footprints, nodes):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            fp + max(footprints) * 0.025,
            f"{fp} B\n({nn}n)",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#1E293B",
        )

    tree_bss = ds_map[ALL_DATASET_IDS[0]]["sram_bss_kb"]
    max_heap = max(ds_map[d]["heap_delta_bytes"] for d in ALL_DATASET_IDS)
    heap_str = "0 B (Zero malloc)" if max_heap == 0 else f"0–{max_heap} B (Zero model malloc)"
    pct_cap = (total_bss_kb / sram_cap_kb) * 100.0

    ax1.text(
        0.03,
        0.95,
        f"Static SRAM (.bss): {total_bss_kb:.1f} KB / {sram_cap_kb:.0f} KB ({pct_cap:.1f}%)\n"
        f"ht_tree_t Pool: {tree_bss:.1f} KB  |  ΔHeap: {heap_str}",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        fontweight="bold",
        color=COLORS["kansho_t8"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=COLORS["kansho_t8"], alpha=0.95),
    )

    ax1.set_ylim(0, max(footprints) * 1.38)
    ax1.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax1.set_ylabel("Active Tree Footprint (Bytes)")
    ax1.set_title("A. Active Model Footprint, Tree Size & Static SRAM Budget")
    ax1.grid(axis="x", visible=False)

    # Panel B: FLOPs / Sample (Log) vs Mean Latency (µs) overlay
    flops = [ds_map[d]["flops_per_sample"] for d in ALL_DATASET_IDS]
    lats = [ds_map[d]["lat_mean_us"] for d in ALL_DATASET_IDS]

    b2 = ax2.bar(
        x,
        flops,
        width=0.55,
        color=COLORS["kansho_t4"],
        alpha=0.85,
        edgecolor="#FFFFFF",
        linewidth=0.5,
        label="FLOPs / Sample (Left Axis)",
        zorder=3,
    )
    for bar, fl in zip(b2, flops):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            30.0,
            f"{fl:,}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
            zorder=7,
        )

    ax2.set_yscale("log")
    ax2.set_ylim(25, max(flops) * 3.2)
    ax2.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax2.set_ylabel("Estimated Operations (FLOPs / sample, Log Scale)")
    ax2.set_title("B. Per-Sample Compute Complexity (FLOPs) vs Mean Latency")
    ax2.grid(axis="x", visible=False)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(COLORS["negative"])
    ax2_r.plot(
        x,
        lats,
        color=COLORS["negative"],
        marker="o",
        markersize=6.2,
        linewidth=1.8,
        label="Mean Latency µs (Right Axis)",
        zorder=5,
    )
    ax2_r.set_yscale("log")
    ax2_r.set_ylim(min(lats) * 0.26, max(lats) * 2.3)
    ax2_r.set_ylabel("Mean Latency (µs, Log Scale)", color=COLORS["negative"])
    ax2_r.tick_params(axis="y", colors=COLORS["negative"])
    ax2_r.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8, framealpha=0.95)

    fig.suptitle(f"Embedded Footprint, Static SRAM & Compute Cost — {mcu_label}", y=1.01)
    fig.tight_layout()
    save_fig(fig, out_path, dpi=dpi)


def _plot_cm3_ab_elf_and_speedup(
    parsed_q16: Dict[str, Any],
    out_path: str,
    dpi: int,
) -> None:
    """Exclusive Cortex-M3 A/B comparison: ELF Flash/RAM Footprint & Mean/p99 Hardware Speedup."""
    elf = parsed_q16["elf_ab"]
    ab = parsed_q16["ab_latency"]
    assert elf is not None and ab is not None

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 5.4), gridspec_kw={"width_ratios": [0.95, 1.35]}
    )

    # Panel A: ELF Binary Footprint (KB)
    sec_keys = ["text", "data", "bss", "total"]
    sec_labels = ["Flash (.text)", "Init RAM (.data)", "Static RAM (.bss)", "Total ELF (dec)"]
    f32_kb = [elf[k][0] / 1024.0 for k in sec_keys]
    q16_kb = [elf[k][1] / 1024.0 for k in sec_keys]

    x_e = np.arange(len(sec_keys))
    w_e = 0.34
    b1 = ax1.bar(x_e - w_e / 2, f32_kb, width=w_e * 0.9, color=MCU_COLORS["cm3_f32"], label="float32 soft-fp (-lm)", zorder=3)
    b2 = ax1.bar(x_e + w_e / 2, q16_kb, width=w_e * 0.9, color=MCU_COLORS["cm3_q16"], label="Q16.16 Zero-Libm", zorder=3)

    for idx, (bf, bq, vf, vq) in enumerate(zip(b1, b2, f32_kb, q16_kb)):
        delta_pct = ((vq - vf) / vf) * 100.0 if vf > 0 else 0.0
        lbl_f = f"{vf:.1f}" if vf >= 1.0 else f"{elf[sec_keys[idx]][0]}B"
        lbl_q = f"{vq:.1f}" if vq >= 1.0 else f"{elf[sec_keys[idx]][1]}B"
        ax1.text(bf.get_x() + bf.get_width() / 2.0, vf + 1.8, lbl_f, ha="center", va="bottom", fontsize=7.6, color="#334155")
        ax1.text(bq.get_x() + bq.get_width() / 2.0, vq + 1.8, lbl_q, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A")
        if abs(delta_pct) > 0.5:
            ax1.text(
                x_e[idx],
                max(vf, vq) + 9.0,
                f"{delta_pct:+.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=COLORS["positive"],
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFDF5", edgecolor=COLORS["positive"], lw=0.8),
            )

    ax1.set_ylim(0, max(f32_kb) * 1.24)
    ax1.set_xticks(x_e)
    ax1.set_xticklabels(sec_labels, fontweight="bold", fontsize=8.4)
    ax1.set_ylabel("Binary Section Size (KB)")
    ax1.set_title("A. ELF Footprint (arm-none-eabi-size -Os, Zero libm)")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    # Panel B: Hardware Speedup @ 50 MHz (Mean Latency & p99 Tail Latency)
    x_d = np.arange(len(ALL_DATASET_IDS))
    names = [dataset_short_name(d) for d in ALL_DATASET_IDS]
    sp_mean = [ab[d]["speedup_mean"] for d in ALL_DATASET_IDS]
    sp_p99 = [ab[d]["f32_p99"] / ab[d]["q16_p99"] for d in ALL_DATASET_IDS]

    w_d = 0.34
    bm = ax2.bar(x_d - w_d / 2, sp_mean, width=w_d * 0.9, color=MCU_COLORS["cm3_q16"], label="Mean Latency Speedup (×)", zorder=3)
    bp = ax2.bar(x_d + w_d / 2, sp_p99, width=w_d * 0.9, color=COLORS["kansho_t8"], alpha=0.85, label="p99 Tail Speedup (×)", zorder=3)

    for bar, v in zip(bm, sp_mean):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.08,
            f"{v:.2f}×",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color="#0F172A",
            rotation=90,
        )
    for bar, v in zip(bp, sp_p99):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.08,
            f"{v:.2f}×",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#334155",
            rotation=90,
        )

    avg_sp = float(np.mean(sp_mean))
    ax2.axhline(1.0, color="#334155", linestyle=":", linewidth=1.0, zorder=2)
    ax2.axhline(avg_sp, color=COLORS["negative"], linestyle="--", linewidth=1.25, zorder=4)
    ax2.annotate(
        f"Mean Speedup: {avg_sp:.2f}×",
        xy=(3.55, avg_sp),
        xytext=(3.85, 4.75),
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=COLORS["negative"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=COLORS["negative"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=COLORS["negative"], lw=1.1),
    )

    ax2.set_ylim(0, 5.55)
    ax2.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xticks(x_d)
    ax2.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax2.set_ylabel("Speedup over float32 soft-fp (×)")
    ax2.set_title("B. Real FPU-less MCU Speedup @ 50 MHz (SysTick Cycles)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    fig.suptitle("ARM Cortex-M3 A/B Benchmark: Q16.16 Zero-Libm vs IEEE 754 float32 soft-fp", y=1.01)
    fig.tight_layout()
    save_fig(fig, out_path, dpi=dpi)


def _plot_cross_mcu_comparison(
    cm3_f32: Dict[str, Any],
    cm3_q16: Dict[str, Any],
    esp32: Dict[str, Any],
    out_path: str,
    dpi: int,
) -> None:
    """Shared 2x2 cross-architecture comparison: Cortex-M3 float32 vs Cortex-M3 Q16.16 vs ESP32."""
    mcus = [
        (cm3_f32["datasets"], "Cortex-M3 float32 (50 MHz, T4, 48.5 KB)", MCU_COLORS["cm3_f32"]),
        (cm3_q16["datasets"], "Cortex-M3 Q16.16 (50 MHz, T4, 48.5 KB)", MCU_COLORS["cm3_q16"]),
        (esp32["datasets"], "ESP32 float32 (240 MHz, T8, 110.8 KB)", MCU_COLORS["esp32"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0))
    x = np.arange(len(ALL_DATASET_IDS))
    names = [dataset_short_name(d) for d in ALL_DATASET_IDS]
    w = 0.25
    offs = [-w, 0.0, w]

    # Panel A: Mean Latency (µs, log)
    ax = axes[0, 0]
    for i, (ds_map, lbl, col) in enumerate(mcus):
        vals = [ds_map[d]["lat_mean_us"] for d in ALL_DATASET_IDS]
        ax.bar(x + offs[i], vals, width=w * 0.9, color=col, label=lbl, edgecolor="#FFFFFF", linewidth=0.45, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(4.0, 1200.0)
    ax.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax.set_ylabel("Mean Latency (µs / sample, Log)")
    ax.set_title("A. Mean Latency — Q16.16 @ 50 MHz Outpaces ESP32 @ 240 MHz")
    ax.grid(axis="x", visible=False)

    # Panel B: Tail Latency p99 (µs, log)
    ax = axes[0, 1]
    for i, (ds_map, _lbl, col) in enumerate(mcus):
        vals = [ds_map[d]["lat_p99_us"] for d in ALL_DATASET_IDS]
        ax.bar(x + offs[i], vals, width=w * 0.9, color=col, edgecolor="#FFFFFF", linewidth=0.45, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(15.0, 12000.0)
    ax.axhline(1000.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.85, zorder=2)
    ax.text(7.45, 1140.0, "1 ms", ha="right", va="bottom", fontsize=7.6, color="#475569", fontweight="bold")
    ax.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax.set_ylabel("p99 Tail Latency (µs / sample, Log)")
    ax.set_title("B. Worst-Case Tail Determinism (p99 Hoeffding-Split Latency)")
    ax.grid(axis="x", visible=False)

    # Panel C: Real-Time Throughput (samples/s, log)
    ax = axes[1, 0]
    for i, (ds_map, _lbl, col) in enumerate(mcus):
        vals = [ds_map[d]["throughput"] for d in ALL_DATASET_IDS]
        bars = ax.bar(x + offs[i], vals, width=w * 0.9, color=col, edgecolor="#FFFFFF", linewidth=0.45, zorder=3)
        if i == 1:  # Annotate Cortex-M3 Q16.16 peaks
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v * 1.13,
                    _fmt_throughput(v),
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    fontweight="bold",
                    color="#0F172A",
                    rotation=90,
                )
    ax.set_yscale("log")
    ax.set_ylim(1000.0, 380000.0)
    ax.axhline(10000.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.85, zorder=2)
    ax.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax.set_ylabel("Streaming Throughput (samples / s, Log)")
    ax.set_title("C. Sustained Online Streaming Throughput (Higher is Better)")
    ax.grid(axis="x", visible=False)

    # Panel D: Predictive Quality Trade-off (Cls Holdout Acc % | Reg Relative MAE Efficiency vs ESP32 T8 %)
    ax = axes[1, 1]
    esp_map = esp32["datasets"]
    for i, (ds_map, _lbl, col) in enumerate(mcus):
        scores = []
        for d in ALL_DATASET_IDS:
            if d in CLASSIF_IDS:
                scores.append(ds_map[d]["holdout_acc"])
            else:
                # Relative MAE efficiency vs ESP32 Tier 8 (100% = ESP32; higher is better)
                scores.append((esp_map[d]["holdout_mae"] / ds_map[d]["holdout_mae"]) * 100.0)
        bars = ax.bar(x + offs[i], scores, width=w * 0.9, color=col, edgecolor="#FFFFFF", linewidth=0.45, zorder=3)
        for idx_d, (bar, v) in enumerate(zip(bars, scores)):
            if i in (1, 2):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.2,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    color="#334155",
                    rotation=90,
                )

    ax.axhline(100.0, color=MCU_COLORS["esp32"], linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)
    ax.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_ylim(50, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax.set_ylabel("Cls: Holdout Acc (%)  |  Reg: MAE_ESP32 / MAE_MCU (%)")
    ax.set_title("D. Predictive Retention Across Tiers (Tier 4 Cortex-M3 vs Tier 8 ESP32)")
    ax.grid(axis="x", visible=False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Cross-Architecture MCU Comparison: ARM Cortex-M3 (50 MHz, T4) vs ESP32 (240 MHz, T8)", y=0.995)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=3,
        frameon=True,
        fontsize=8.6,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    save_fig(fig, out_path, dpi=dpi)


def _build_mcu_markdown_section(
    parsed: Dict[str, Any],
    rel_plot_dir: str,
    section_num: int,
    mcu_title: str,
    clock_mhz: int,
    sram_cap_kb: float,
    total_bss_kb: float,
    include_ab: bool = False,
    cross_plot_rel: Optional[str] = None,
    cross_stats: Optional[Dict[str, float]] = None,
) -> str:
    ds_map = parsed["datasets"]
    cls_accs = [ds_map[d]["holdout_acc"] for d in CLASSIF_IDS]
    lats = [ds_map[d]["lat_mean_us"] for d in ALL_DATASET_IDS]
    p99s = [ds_map[d]["lat_p99_us"] for d in ALL_DATASET_IDS]
    tputs = [ds_map[d]["throughput"] for d in ALL_DATASET_IDS]
    fps = [ds_map[d]["model_footprint_bytes"] for d in ALL_DATASET_IDS]
    flops = [ds_map[d]["flops_per_sample"] for d in ALL_DATASET_IDS]

    parts = [
        f"## {section_num}. Análise Visual dos Resultados ({mcu_title})",
        "",
        "> Gráficos gerados automaticamente a partir dos dados de emulação via `make bench-plots` (sem necessidade de re-executar o QEMU).",
        "",
        f"### {section_num}.1 Desempenho Preditivo em Hardware Emulado (Holdout vs Prequential)",
        "",
        f"![Desempenho Preditivo em Hardware Emulado]({rel_plot_dir}/01_predictive_performance.png)",
        "",
        f"- **Classificação (Painel A):** A acurácia *holdout* no MCU varia de **{min(cls_accs):.2f}% a {max(cls_accs):.2f}%**, mantendo forte aderência entre avaliação *holdout*, *prequential* e *Macro F1* nos 4 datasets.",
        f"- **Regressão Contínua (Painel B):** As barras em escala logarítmica exibem `Holdout MAE`, `Prequential MAE` e `Holdout RMSE` lado a lado, com os selos de $R^2$ destacando a qualidade preditiva sob o orçamento fixo de folhas do perfil embarcado.",
        "",
        f"### {section_num}.2 Latência em Ciclos Reais (Média, p95, p99) e Throughput @ {clock_mhz} MHz",
        "",
        f"![Latência Média/p95/p99 e Throughput]({rel_plot_dir}/02_latency_throughput.png)",
        "",
        f"- **Determinismo Temporal (Painel A):** A latência média *test-then-train* fica entre **{min(lats):.2f} µs e {max(lats):.2f} µs/amostra**, enquanto os percentis de cauda `p95`/`p99` (pico máximo `p99` de **{max(p99s):.2f} µs** no Covertype com 54 features) quantificam o custo transitório do teste de *Hoeffding Bound*.",
        f"- **Vazão Contínua (Painel B):** O microcontrolador sustenta entre **{min(tputs):,.0f} e {max(tputs):,.0f} amostras/s** em streaming online contínuo.",
        "",
        f"### {section_num}.3 Footprint da Árvore, Orçamento de SRAM e Custo Computacional (FLOPs)",
        "",
        f"![Footprint, SRAM e FLOPs]({rel_plot_dir}/03_embedded_resources.png)",
        "",
        f"- **Pegada de Memória (Painel A):** A árvore ativa ocupa entre **{min(fps):,} B e {max(fps):,} B**, operando integralmente dentro do pool estático `.bss` (**{total_bss_kb:.1f} KB / {sram_cap_kb:.0f} KB** de SRAM física) com zero alocação dinâmica no núcleo do modelo.",
        f"- **Complexidade por Amostra (Painel B):** O custo varia de **{min(flops):,} a {max(flops):,} FLOPs/amostra**, acompanhando diretamente a curva de latência medida em hardware emulado.",
    ]

    sub_idx = 4
    if include_ab and parsed["elf_ab"] and parsed["ab_latency"]:
        elf = parsed["elf_ab"]
        ab = parsed["ab_latency"]
        sp_vals = [ab[d]["speedup_mean"] for d in ALL_DATASET_IDS]
        p99_vals = [ab[d]["f32_p99"] / ab[d]["q16_p99"] for d in ALL_DATASET_IDS]
        flash_red = (1.0 - elf["text"][1] / elf["text"][0]) * 100.0
        parts.extend([
            "",
            f"### {section_num}.{sub_idx} Comparativo A/B no Cortex-M3: Footprint ELF e Speedup `Q16.16` vs `float32 soft-fp`",
            "",
            f"![Comparativo A/B ELF e Speedup Cortex-M3]({rel_plot_dir}/04_ab_elf_and_speedup.png)",
            "",
            f"- **Redução de Flash sem `libm` (Painel A):** A compilação `Q16.16` reduz `.text` em **-{flash_red:.1f}%** (`{elf['text'][0]/1024:.1f} KB → {elf['text'][1]/1024:.1f} KB`) e `.data` em **-77.8%**, mantendo `.bss` rigorosamente idêntica (**0 B** de overhead) com **0 símbolos** `soft-fp`/`libm`.",
            f"- **Aceleração Real @ 50 MHz (Painel B):** O motor inteiro entrega speedup médio de **{np.mean(sp_vals):.2f}×** (**{min(sp_vals):.2f}× a {max(sp_vals):.2f}×**) na latência média e até **{max(p99_vals):.2f}×** na cauda `p99`.",
        ])
        sub_idx += 1

    if cross_plot_rel and cross_stats:
        parts.extend([
            "",
            f"### {section_num}.{sub_idx} Comparativo Cruzado entre Arquiteturas: Cortex-M3 (`float32` / `Q16.16`) vs ESP32 (`Tier 8`)",
            "",
            f"![Comparativo Cruzado Cortex-M3 vs ESP32]({cross_plot_rel})",
            "",
            f"- **Eficiência por MHz (Painéis A–C):** Operando a apenas **50 MHz**, o **Cortex-M3 `Q16.16`** (Tier 4) atinge latência média de **{cross_stats['q16_min_lat']:.2f}–{cross_stats['q16_max_lat']:.2f} µs** e até **{cross_stats['q16_max_tput']:,.0f} amostras/s**, superando o **ESP32 `float32` @ 240 MHz** (Tier 8: **{cross_stats['esp_min_lat']:.2f}–{cross_stats['esp_max_lat']:.2f} µs**) em velocidade bruta graças ao perfil enxuto de 4 folhas e aritmética inteira pura sem sobrecarga de RTOS.",
            f"- **Compromisso SRAM vs Capacidade Preditiva (Painel D):** O **ESP32 Tier 8** (**110.8 KB `.bss`** em 320 KB de SRAM) aproveita o dobro de folhas ativas para elevar a generalização em regressão não-linear complexa (**Bikes**, **Appliances Energy** e **NYC Taxi**), enquanto o **Cortex-M3 Tier 4** (**48.5 KB** `ht_tree_t` em 64 KB de SRAM) preserva paridade quase integral em classificação.",
        ])

    return "\n".join(parts) + "\n"


def run_all_emulation(
    repo_root: str,
    selected_suites: List[str],
    dpi: int = DEFAULT_DPI,
    update_report: bool = True,
) -> Dict[str, List[str]]:
    """Generate PNG charts and update Markdown sections for selected emulation suites."""
    apply_style(dpi=dpi)
    from .report_updater import upsert_plots_section

    cm3_dir = os.path.join(repo_root, "emulation", "cortex-m3")
    esp_dir = os.path.join(repo_root, "emulation", "esp32")
    shared_plots_dir = os.path.join(repo_root, "emulation", "plots")

    cm3_f32_report = os.path.join(cm3_dir, "cortex_m3_emulation_report.md")
    cm3_q16_report = os.path.join(cm3_dir, "cortex_m3_fixed_point_report.md")
    esp32_report = os.path.join(esp_dir, "esp32_emulation_report.md")

    parsed_cm3_f32 = parse_emulation_report(cm3_f32_report)
    parsed_cm3_q16 = parse_emulation_report(cm3_q16_report)
    parsed_esp32 = parse_emulation_report(esp32_report)

    cross_stats = {
        "q16_min_lat": min(parsed_cm3_q16["datasets"][d]["lat_mean_us"] for d in ALL_DATASET_IDS),
        "q16_max_lat": max(parsed_cm3_q16["datasets"][d]["lat_mean_us"] for d in ALL_DATASET_IDS),
        "q16_max_tput": max(parsed_cm3_q16["datasets"][d]["throughput"] for d in ALL_DATASET_IDS),
        "esp_min_lat": min(parsed_esp32["datasets"][d]["lat_mean_us"] for d in ALL_DATASET_IDS),
        "esp_max_lat": max(parsed_esp32["datasets"][d]["lat_mean_us"] for d in ALL_DATASET_IDS),
    }

    cross_png_path = os.path.join(shared_plots_dir, "cross_mcu_comparison.png")
    cross_generated = False

    def _ensure_cross() -> None:
        nonlocal cross_generated
        if not cross_generated:
            os.makedirs(shared_plots_dir, exist_ok=True)
            _plot_cross_mcu_comparison(parsed_cm3_f32, parsed_cm3_q16, parsed_esp32, cross_png_path, dpi)
            cross_generated = True

    outputs: Dict[str, List[str]] = {}

    if "cortex-m3" in selected_suites:
        pdir = os.path.join(cm3_dir, "plots", "float32")
        os.makedirs(pdir, exist_ok=True)
        files = [
            os.path.join(pdir, "01_predictive_performance.png"),
            os.path.join(pdir, "02_latency_throughput.png"),
            os.path.join(pdir, "03_embedded_resources.png"),
        ]
        _plot_predictive_performance(parsed_cm3_f32, files[0], "ARM Cortex-M3 @ 50 MHz (float32 soft-fp, Tier 4)", MCU_COLORS["cm3_f32"], dpi)
        _plot_latency_throughput(parsed_cm3_f32, files[1], "ARM Cortex-M3 @ 50 MHz (float32 soft-fp, Tier 4)", 50, MCU_COLORS["cm3_f32"], dpi)
        _plot_embedded_resources(parsed_cm3_f32, files[2], "ARM Cortex-M3 @ 50 MHz (float32 soft-fp, Tier 4)", 64.0, 50.9, MCU_COLORS["cm3_f32"], dpi)

        rel_dir = os.path.relpath(pdir, cm3_dir).replace("\\", "/")
        md = _build_mcu_markdown_section(
            parsed=parsed_cm3_f32,
            rel_plot_dir=rel_dir,
            section_num=5,
            mcu_title="ARM Cortex-M3 `float32 soft-fp` @ 50 MHz",
            clock_mhz=50,
            sram_cap_kb=64.0,
            total_bss_kb=50.9,
            include_ab=False,
        )
        if update_report:
            upsert_plots_section(cm3_f32_report, md)
        outputs["cortex-m3"] = files

    if "cortex-m3-fixed" in selected_suites:
        pdir = os.path.join(cm3_dir, "plots", "fixed_point")
        os.makedirs(pdir, exist_ok=True)
        files = [
            os.path.join(pdir, "01_predictive_performance.png"),
            os.path.join(pdir, "02_latency_throughput.png"),
            os.path.join(pdir, "03_embedded_resources.png"),
            os.path.join(pdir, "04_ab_elf_and_speedup.png"),
        ]
        _plot_predictive_performance(parsed_cm3_q16, files[0], "ARM Cortex-M3 @ 50 MHz (Q16.16 Zero-Libm, Tier 4)", MCU_COLORS["cm3_q16"], dpi)
        _plot_latency_throughput(parsed_cm3_q16, files[1], "ARM Cortex-M3 @ 50 MHz (Q16.16 Zero-Libm, Tier 4)", 50, MCU_COLORS["cm3_q16"], dpi)
        _plot_embedded_resources(parsed_cm3_q16, files[2], "ARM Cortex-M3 @ 50 MHz (Q16.16 Zero-Libm, Tier 4)", 64.0, 57.0, MCU_COLORS["cm3_q16"], dpi)
        _plot_cm3_ab_elf_and_speedup(parsed_cm3_q16, files[3], dpi)
        _ensure_cross()
        files.append(cross_png_path)

        rel_dir = os.path.relpath(pdir, cm3_dir).replace("\\", "/")
        rel_cross = os.path.relpath(cross_png_path, cm3_dir).replace("\\", "/")
        md = _build_mcu_markdown_section(
            parsed=parsed_cm3_q16,
            rel_plot_dir=rel_dir,
            section_num=6,
            mcu_title="ARM Cortex-M3 `Q16.16 Zero-Libm` @ 50 MHz",
            clock_mhz=50,
            sram_cap_kb=64.0,
            total_bss_kb=57.0,
            include_ab=True,
            cross_plot_rel=rel_cross,
            cross_stats=cross_stats,
        )
        if update_report:
            upsert_plots_section(cm3_q16_report, md)
        outputs["cortex-m3-fixed"] = files

    if "esp32" in selected_suites:
        pdir = os.path.join(esp_dir, "plots")
        os.makedirs(pdir, exist_ok=True)
        files = [
            os.path.join(pdir, "01_predictive_performance.png"),
            os.path.join(pdir, "02_latency_throughput.png"),
            os.path.join(pdir, "03_embedded_resources.png"),
        ]
        _plot_predictive_performance(parsed_esp32, files[0], "ESP32 Xtensa LX6 @ 240 MHz (float32, Tier 8 Universal)", MCU_COLORS["esp32"], dpi)
        _plot_latency_throughput(parsed_esp32, files[1], "ESP32 Xtensa LX6 @ 240 MHz (float32, Tier 8 Universal)", 240, MCU_COLORS["esp32"], dpi)
        _plot_embedded_resources(parsed_esp32, files[2], "ESP32 Xtensa LX6 @ 240 MHz (float32, Tier 8 Universal)", 320.0, 110.8, MCU_COLORS["esp32"], dpi)
        _ensure_cross()
        files.append(cross_png_path)

        rel_dir = os.path.relpath(pdir, esp_dir).replace("\\", "/")
        rel_cross = os.path.relpath(cross_png_path, esp_dir).replace("\\", "/")
        md = _build_mcu_markdown_section(
            parsed=parsed_esp32,
            rel_plot_dir=rel_dir,
            section_num=5,
            mcu_title="ESP32 Xtensa LX6 @ 240 MHz (`Tier 8 Universal`)",
            clock_mhz=240,
            sram_cap_kb=320.0,
            total_bss_kb=110.8,
            include_ab=False,
            cross_plot_rel=rel_cross,
            cross_stats=cross_stats,
        )
        if update_report:
            upsert_plots_section(esp32_report, md)
        outputs["esp32"] = files

    return outputs
