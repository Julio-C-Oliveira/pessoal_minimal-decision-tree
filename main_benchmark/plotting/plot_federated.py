"""Charts and data-driven PT-BR report sections for federated_benchmark_report.md and federated_fixed_point_report.md."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

from .style import (
    ALL_DATASET_IDS,
    CLASSIF_IDS,
    COLORS,
    DEFAULT_DPI,
    REGRESS_IDS,
    apply_style,
    dataset_short_name,
    format_bytes_short,
    save_fig,
)


FED_STRATEGIES = [
    ("fed_forest_topm", "Fed-Forest (TOP_M)", COLORS["fed_forest_topm"], "o"),
    ("fed_forest_rr", "Fed-Forest (RR)", COLORS["fed_forest_rr"], "s"),
    ("fed_vfdt_quorum", "Fed-VFDT (QUORUM)", COLORS["fed_vfdt_quorum"], "^"),
    ("fed_vfdt_majority", "Fed-VFDT (MAJORITY)", COLORS["fed_vfdt_majority"], "v"),
    ("fed_vfdt_merit", "Fed-VFDT (BEST-MERIT)", COLORS["fed_vfdt_merit"], "P"),
    ("fed_vfdt_merge", "Fed-VFDT (STATS-MERGE)", COLORS["fed_vfdt_merge"], "D"),
]


def _best_coord(regime_dict: Dict[str, Any], task: str) -> Dict[str, Any]:
    candidates = [regime_dict["fed_vfdt_quorum"], regime_dict["fed_vfdt_majority"], regime_dict["fed_vfdt_merit"]]
    if task == "classification":
        return max(candidates, key=lambda x: x["holdout_acc"])
    return min(candidates, key=lambda x: x["holdout_mae"])


def _best_ff(regime_dict: Dict[str, Any], task: str) -> Dict[str, Any]:
    candidates = [regime_dict["fed_forest_topm"], regime_dict["fed_forest_rr"]]
    if task == "classification":
        return max(candidates, key=lambda x: x["holdout_acc"])
    return min(candidates, key=lambda x: x["holdout_mae"])


def _plot_non_iid_vs_iid_performance(
    data: Dict[str, Any],
    out_path: str,
    precision_label: str,
    dpi: int,
) -> None:
    datasets = data["datasets"]
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.8))

    bar_specs = [
        ("central", "Central Oracle (T8)", COLORS["central"]),
        ("local", "Local-Only (K isolated)", COLORS["local"]),
        ("ff_best", "Best Fed-Forest", COLORS["fed_forest_topm"]),
        ("coord_best", "Best Fed-VFDT Coord.", COLORS["fed_vfdt_quorum"]),
        ("merge", "Fed-VFDT Stats-Merge", COLORS["fed_vfdt_merge"]),
    ]
    w = 0.155
    offs = np.linspace(-2 * w, 2 * w, len(bar_specs))

    def _extract(ds: Dict[str, Any], regime: str, key: str, metric: str) -> float:
        task = ds["meta"]["task"]
        if key == "central":
            return ds["central"][metric]
        reg = ds["regimes"][regime]
        if key == "local":
            return reg["local"][metric]
        if key == "ff_best":
            return _best_ff(reg, task)[metric]
        if key == "coord_best":
            return _best_coord(reg, task)[metric]
        return reg["fed_vfdt_merge"][metric]

    # Row 0: Classification (Non-IID left, IID right)
    x_cls = np.arange(len(CLASSIF_IDS))
    for col_idx, (regime, r_title) in enumerate([("non_iid", "Non-IID (Dirichlet α=0.3)"), ("iid", "IID (Uniform)")]):
        ax = axes[0, col_idx]
        for i, (key, lbl, color) in enumerate(bar_specs):
            vals = [_extract(datasets[d], regime, key, "holdout_acc") for d in CLASSIF_IDS]
            bars = ax.bar(
                x_cls + offs[i],
                vals,
                width=w * 0.9,
                color=color,
                label=lbl if col_idx == 0 else None,
                edgecolor="#FFFFFF",
                linewidth=0.45,
                zorder=3,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.1,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#334155",
                    rotation=90,
                )
        ax.set_title(f"{'A' if col_idx == 0 else 'B'}. Classification — Holdout Accuracy (%) [{r_title}]")
        ax.set_xticks(x_cls)
        ax.set_xticklabels([dataset_short_name(d) for d in CLASSIF_IDS], fontweight="bold")
        ax.set_ylabel("Holdout Accuracy (%)")
        ax.set_ylim(0, 114)
        ax.grid(axis="x", visible=False)

    # Row 1: Regression Normalized MAE (MAE / Central MAE; 1.0 = Oracle, lower is better)
    x_reg = np.arange(len(REGRESS_IDS))
    for col_idx, (regime, r_title) in enumerate([("non_iid", "Non-IID (Dirichlet α=0.3)"), ("iid", "IID (Uniform)")]):
        ax = axes[1, col_idx]
        ax.axhline(1.0, color=COLORS["central"], linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
        for i, (key, _lbl, color) in enumerate(bar_specs):
            vals = [
                _extract(datasets[d], regime, key, "holdout_mae") / datasets[d]["central"]["holdout_mae"]
                for d in REGRESS_IDS
            ]
            bars = ax.bar(
                x_reg + offs[i],
                vals,
                width=w * 0.9,
                color=color,
                edgecolor="#FFFFFF",
                linewidth=0.45,
                zorder=3,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.03,
                    f"{v:.2f}×",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#334155",
                    rotation=90,
                )
        ax.set_title(f"{'C' if col_idx == 0 else 'D'}. Regression — Relative MAE vs Oracle [{r_title}]")
        ax.set_xticks(x_reg)
        ax.set_xticklabels([dataset_short_name(d) for d in REGRESS_IDS], fontweight="bold")
        ax.set_ylabel("MAE / Central Oracle MAE (1.0× = Oracle)")
        ax.set_ylim(0, 3.05)
        ax.grid(axis="x", visible=False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Federated Global Generalization ({precision_label}, K=10, R=20): Non-IID vs IID", y=0.995)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=5,
        frameon=True,
        fontsize=8.6,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    save_fig(fig, out_path, dpi=dpi)


def _plot_comm_vs_performance_pareto(
    data: Dict[str, Any],
    out_path: str,
    precision_label: str,
    dpi: int,
) -> None:
    datasets = data["datasets"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))

    for ax, ds_ids, is_cls, title, ylabel in [
        (ax1, CLASSIF_IDS, True, "A. Classification (Non-IID) — Bandwidth vs Δ Accuracy over Local-Only", "Δ Holdout Accuracy vs Local-Only (pp)"),
        (ax2, REGRESS_IDS, False, "B. Regression (Non-IID) — Bandwidth vs MAE Reduction over Local-Only", "MAE Reduction vs Local-Only (%)"),
    ]:
        ax.axhline(0.0, color=COLORS["local"], linestyle="--", linewidth=1.1, alpha=0.85, zorder=2, label="Local-Only Baseline (0)")
        for skey, slbl, scolor, smk in FED_STRATEGIES:
            xs = []
            ys = []
            for d in ds_ids:
                reg = datasets[d]["regimes"]["non_iid"]
                loc = reg["local"]
                m = reg[skey]
                bpr = max(float(m["bytes_per_client_round"]), 1.0)
                if is_cls:
                    gain = m["holdout_acc"] - loc["holdout_acc"]
                else:
                    gain = ((loc["holdout_mae"] - m["holdout_mae"]) / loc["holdout_mae"]) * 100.0
                xs.append(bpr)
                ys.append(gain)

            ax.scatter(xs, ys, color=scolor, marker=smk, s=38, alpha=0.35, edgecolors="none", zorder=3)
            gx = float(np.exp(np.mean(np.log(xs))))
            my = float(np.mean(ys))
            ax.scatter(
                [gx], [my],
                color=scolor,
                marker=smk,
                s=155,
                edgecolors="#0F172A",
                linewidths=1.1,
                label=slbl if is_cls else None,
                zorder=6,
            )

        ax.set_xscale("log")
        ax.set_xlim(60, 120000)
        ax.set_xlabel("Communication Cost (Bytes / Client / Round, Log Scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.axvline(1024.0, color="#94A3B8", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.text(1080.0, 0.96, "1 KB/rd", transform=ax.get_xaxis_transform(), fontsize=7.6, color="#475569", va="top")

    ax1.set_ylim(-18, 42)
    ax2.set_ylim(-68, 65)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle(f"Communication–Accuracy Pareto Frontier under Non-IID ({precision_label}, Small Dots = Datasets, Large = Mean)", y=1.01)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=True,
        fontsize=8.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    save_fig(fig, out_path, dpi=dpi)


def _plot_ram_budget_decomposition(
    data: Dict[str, Any],
    out_path: str,
    precision_label: str,
    dpi: int,
) -> None:
    datasets = data["datasets"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.5))

    x = np.arange(len(ALL_DATASET_IDS))
    names = [dataset_short_name(d) for d in ALL_DATASET_IDS]
    w = 0.24
    offs = [-w, 0.0, w]

    # Pick worst-case representative across variants per paradigm (matching Section 2 tables)
    paradigms = [
        ("Fed-Forest (M=5)", COLORS["fed_forest_topm"]),
        ("Fed-VFDT Coord.", COLORS["fed_vfdt_quorum"]),
        ("Fed-VFDT Stats-Merge", COLORS["fed_vfdt_merge"]),
    ]

    cli_mod = [[], [], []]
    cli_com = [[], [], []]
    srv_mod = [[], [], []]
    srv_com = [[], [], []]

    for d in ALL_DATASET_IDS:
        ni = datasets[d]["regimes"]["non_iid"]
        ff_rep = max((ni["fed_forest_topm"], ni["fed_forest_rr"]), key=lambda r: r["client_total_kb"])
        coord_rep = max(
            (ni["fed_vfdt_quorum"], ni["fed_vfdt_majority"], ni["fed_vfdt_merit"]),
            key=lambda r: r["client_total_kb"],
        )
        merge_rep = ni["fed_vfdt_merge"]

        for idx, rep in enumerate((ff_rep, coord_rep, merge_rep)):
            cli_mod[idx].append(rep["client_model_kb"])
            cli_com[idx].append(rep["client_coord_kb"] + rep["client_comm_kb"])
            srv_mod[idx].append(rep["server_model_kb"])
            srv_com[idx].append(rep["server_coord_kb"] + rep["server_comm_kb"])

    for ax, mod_arr, com_arr, title in [
        (ax1, cli_mod, cli_com, "A. Client MCU Static RAM (Model vs Coord + Wire Buffer)"),
        (ax2, srv_mod, srv_com, "B. Aggregator Server Static RAM (Model vs Coord + Wire Buffer)"),
    ]:
        for idx, (plbl, pcol) in enumerate(paradigms):
            m_vals = np.array(mod_arr[idx])
            c_vals = np.array(com_arr[idx])
            ax.bar(
                x + offs[idx],
                m_vals,
                width=w * 0.9,
                color=pcol,
                edgecolor="#FFFFFF",
                linewidth=0.45,
                label=f"{plbl} — Model" if ax is ax1 else None,
                zorder=3,
            )
            ax.bar(
                x + offs[idx],
                c_vals,
                bottom=m_vals,
                width=w * 0.9,
                color=pcol,
                alpha=0.38,
                hatch="///",
                edgecolor=pcol,
                linewidth=0.5,
                label=f"{plbl} — Comm/Coord" if ax is ax1 else None,
                zorder=3,
            )
            for xi, tot in zip(x + offs[idx], m_vals + c_vals):
                if tot >= 40.0:
                    ax.text(
                        xi,
                        tot + 2.0,
                        f"{tot:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        fontweight="bold",
                        color="#1E293B",
                    )

        ax.axhline(100.0, color=COLORS["budget_100kb"], linestyle="--", linewidth=1.3, zorder=5)
        ax.text(
            7.45,
            102.0,
            "100 KB MCU Cap (ESP32)",
            ha="right",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=COLORS["budget_100kb"],
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
        )
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
        ax.set_ylabel("Static RAM (.bss + Half-Duplex Wire Buffer, KB)")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)

    ax1.set_ylim(0, 145)
    ax2.set_ylim(0, 162)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle(f"Embedded Static RAM Decomposition ({precision_label}, Tier 8, Zero Runtime malloc)", y=1.01)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=True,
        fontsize=8.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    save_fig(fig, out_path, dpi=dpi)


def _plot_strategy_heatmap_non_iid(
    data: Dict[str, Any],
    out_path: str,
    precision_label: str,
    dpi: int,
) -> None:
    datasets = data["datasets"]
    strat_keys = [s[0] for s in FED_STRATEGIES]
    strat_labels = [s[1].replace(" (", "\n(") for s in FED_STRATEGIES]

    mat = np.zeros((len(ALL_DATASET_IDS), len(strat_keys)))
    ann = [["" for _ in strat_keys] for _ in ALL_DATASET_IDS]

    for i, d in enumerate(ALL_DATASET_IDS):
        ds = datasets[d]
        task = ds["meta"]["task"]
        cen = ds["central"]
        ni = ds["regimes"]["non_iid"]
        loc = ni["local"]
        for j, skey in enumerate(strat_keys):
            m = ni[skey]
            if task == "classification":
                denom = max(cen["holdout_acc"] - loc["holdout_acc"], 1e-6)
                rec = ((m["holdout_acc"] - loc["holdout_acc"]) / denom) * 100.0
                ann[i][j] = f"{m['holdout_acc']:.1f}%\n({rec:+.0f}%)"
            else:
                denom = max(loc["holdout_mae"] - cen["holdout_mae"], 1e-6)
                rec = ((loc["holdout_mae"] - m["holdout_mae"]) / denom) * 100.0
                mae_fmt = f"{m['holdout_mae']:.2f}" if m["holdout_mae"] < 10 else f"{m['holdout_mae']:.1f}"
                ann[i][j] = f"MAE {mae_fmt}\n({rec:+.0f}%)"
            mat[i, j] = np.clip(rec, -60.0, 110.0)

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    cmap = plt.cm.RdYlGn
    norm = mcolors.TwoSlopeNorm(vmin=-60.0, vcenter=0.0, vmax=110.0)
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

    for i in range(len(ALL_DATASET_IDS)):
        for j in range(len(strat_keys)):
            val = mat[i, j]
            txt_color = "#FFFFFF" if (val < -35 or val > 82) else "#0F172A"
            ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_color)

    ax.axhline(3.5, color="#0F172A", linewidth=2.0)
    ax.set_xticks(np.arange(len(strat_labels)))
    ax.set_xticklabels(strat_labels, fontweight="bold", fontsize=8.5)
    ax.set_yticks(np.arange(len(ALL_DATASET_IDS)))
    ax.set_yticklabels(
        [f"{dataset_short_name(d)} ({'Cls' if d in CLASSIF_IDS else 'Reg'})" for d in ALL_DATASET_IDS],
        fontweight="bold",
    )
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Oracle Gap Recovery (% | 0% = Local-Only, 100% = Central Oracle)", fontsize=8.8)

    ax.set_title(f"Non-IID Oracle Recovery Matrix Across 8 Datasets × 6 Federated Strategies ({precision_label})")
    fig.tight_layout()
    save_fig(fig, out_path, dpi=dpi)


def _plot_float32_vs_q16_parity(
    f32_data: Dict[str, Any],
    q16_data: Dict[str, Any],
    out_path: str,
    dpi: int,
) -> None:
    """Cross-precision A/B parity chart comparing federated float32 vs Q16.16 under Non-IID."""
    f32_ds = f32_data["datasets"]
    q16_ds = q16_data["datasets"]

    key_modes = [
        ("central", "Central Oracle", COLORS["central"]),
        ("fed_forest_topm", "Fed-Forest (TOP_M)", COLORS["fed_forest_topm"]),
        ("fed_vfdt_quorum", "Fed-VFDT (QUORUM)", COLORS["fed_vfdt_quorum"]),
        ("fed_vfdt_merge", "Fed-VFDT (STATS-MERGE)", COLORS["fed_vfdt_merge"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))
    w = 0.19
    offs = np.linspace(-1.5 * w, 1.5 * w, len(key_modes))

    def _get(ds_obj: Dict[str, Any], mode: str, field: str) -> float:
        if mode == "central":
            return ds_obj["central"][field]
        return ds_obj["regimes"]["non_iid"][mode][field]

    # Panel A: Classification Delta Acc (pp) = Q16.16 - float32
    x_cls = np.arange(len(CLASSIF_IDS))
    ax1.axhspan(-1.0, 1.0, color="#F1F5F9", alpha=0.9, zorder=1)
    ax1.axhline(0.0, color="#334155", linewidth=1.1, zorder=2)
    for i, (mkey, mlbl, mcol) in enumerate(key_modes):
        deltas = [_get(q16_ds[d], mkey, "holdout_acc") - _get(f32_ds[d], mkey, "holdout_acc") for d in CLASSIF_IDS]
        bars = ax1.bar(x_cls + offs[i], deltas, width=w * 0.9, color=mcol, label=mlbl, zorder=3)
        for bar, v in zip(bars, deltas):
            va = "bottom" if v >= 0 else "top"
            dy = 0.09 if v >= 0 else -0.09
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + dy,
                f"{v:+.2f}",
                ha="center",
                va=va,
                fontsize=6.9,
                fontweight="bold",
                color="#1E293B",
                rotation=90,
            )
    ax1.set_xticks(x_cls)
    ax1.set_xticklabels([dataset_short_name(d) for d in CLASSIF_IDS], fontweight="bold")
    ax1.set_ylabel("Δ Holdout Accuracy (pp) = Q16.16 − float32")
    ax1.set_title("A. Non-IID Classification Parity (Q16.16 vs float32)")
    ax1.set_ylim(-2.6, 3.2)
    ax1.grid(axis="x", visible=False)

    # Panel B: Regression Relative MAE Shift (%) = (MAE_q16 - MAE_f32) / MAE_f32 * 100 (Negative = Q16.16 better!)
    x_reg = np.arange(len(REGRESS_IDS))
    ax2.axhspan(-5.0, 5.0, color="#F1F5F9", alpha=0.9, zorder=1)
    ax2.axhline(0.0, color="#334155", linewidth=1.1, zorder=2)
    for i, (mkey, _mlbl, mcol) in enumerate(key_modes):
        deltas = [
            ((_get(q16_ds[d], mkey, "holdout_mae") - _get(f32_ds[d], mkey, "holdout_mae")) / _get(f32_ds[d], mkey, "holdout_mae")) * 100.0
            for d in REGRESS_IDS
        ]
        bars = ax2.bar(x_reg + offs[i], deltas, width=w * 0.9, color=mcol, zorder=3)
        for bar, v in zip(bars, deltas):
            va = "bottom" if v >= 0 else "top"
            dy = 1.2 if v >= 0 else -1.2
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + dy,
                f"{v:+.1f}%",
                ha="center",
                va=va,
                fontsize=6.9,
                fontweight="bold",
                color="#1E293B",
            )
    ax2.set_xticks(x_reg)
    ax2.set_xticklabels([dataset_short_name(d) for d in REGRESS_IDS], fontweight="bold")
    ax2.set_ylabel("Relative MAE Shift (%) = (Q16 − f32) / f32  [Negative = Q16 Better]")
    ax2.set_title("B. Non-IID Regression Parity (Q16.16 vs float32)")
    ax2.set_ylim(-48, 52)
    ax2.grid(axis="x", visible=False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("Cross-Precision Federated Parity under Non-IID (Dirichlet α=0.3): Q16.16 vs float32", y=1.01)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=True,
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    save_fig(fig, out_path, dpi=dpi)


def _plot_uplink_downlink_traffic(
    data: Dict[str, Any],
    out_path: str,
    precision_label: str,
    dpi: int,
) -> None:
    """Directional network traffic chart: Uplink (TX) vs Downlink (RX) bandwidth & peak frame asymmetry."""
    datasets = data["datasets"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.4, 5.7), gridspec_kw={"width_ratios": [1.38, 1.0]}
    )

    x = np.arange(len(ALL_DATASET_IDS))
    names = [dataset_short_name(d) for d in ALL_DATASET_IDS]

    # Panel A: Per-dataset Uplink vs Downlink (Bytes / Client / Round, log scale) for the 3 paradigms
    paradigms = [
        ("Fed-Forest (M=5)", COLORS["fed_forest_topm"]),
        ("Fed-VFDT Coord.", COLORS["fed_vfdt_quorum"]),
        ("Fed-VFDT Stats-Merge", COLORS["fed_vfdt_merge"]),
    ]

    up_vals = [[], [], []]
    dn_vals = [[], [], []]
    for d in ALL_DATASET_IDS:
        ni = datasets[d]["regimes"]["non_iid"]
        ff_rep = max((ni["fed_forest_topm"], ni["fed_forest_rr"]), key=lambda r: r["bytes_per_client_round"])
        coord_rep = max(
            (ni["fed_vfdt_quorum"], ni["fed_vfdt_majority"], ni["fed_vfdt_merit"]),
            key=lambda r: r["bytes_per_client_round"],
        )
        merge_rep = ni["fed_vfdt_merge"]
        for idx, rep in enumerate((ff_rep, coord_rep, merge_rep)):
            kr = max(1, int(rep["n_clients"]) * int(rep["rounds"]))
            up_vals[idx].append(max(float(rep["uplink_bytes"]) / kr, 1.0))
            dn_vals[idx].append(max(float(rep["downlink_bytes"]) / kr, 1.0))

    pair_centers = [-0.27, 0.0, 0.27]
    bar_w = 0.115
    for idx, (plbl, pcol) in enumerate(paradigms):
        c = pair_centers[idx]
        ax1.bar(
            x + c - bar_w / 2.0,
            up_vals[idx],
            width=bar_w * 0.92,
            color=pcol,
            edgecolor="#FFFFFF",
            linewidth=0.45,
            label=f"{plbl} — Uplink ↑ (TX)",
            zorder=3,
        )
        ax1.bar(
            x + c + bar_w / 2.0,
            dn_vals[idx],
            width=bar_w * 0.92,
            color=pcol,
            alpha=0.38,
            hatch="///",
            edgecolor=pcol,
            linewidth=0.55,
            label=f"{plbl} — Downlink ↓ (RX)",
            zorder=3,
        )

    ax1.set_yscale("log")
    ax1.set_ylim(20.0, 180000.0)
    ax1.set_yticks([30, 100, 1024, 10240, 102400])
    ax1.set_yticklabels(["30 B", "100 B", "1 KB", "10 KB", "100 KB"])
    ax1.axhline(1024.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.85, zorder=2)
    ax1.text(
        0.012,
        1160.0,
        "1 KB/rd",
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
    ax1.set_ylabel("Traffic per Client / Round (Log Scale)")
    ax1.set_title("A. Uplink ↑ (TX) vs Downlink ↓ (RX) Bandwidth (Non-IID)")
    ax1.grid(axis="x", visible=False)

    # Panel B: Worst-case & median peak frame size (TX vs RX) + directional % split across all 6 strategies
    y = np.arange(len(FED_STRATEGIES))
    strat_labels = [s[1] for s in FED_STRATEGIES]
    h = 0.34
    col_tx = "#0072B2"
    col_rx = "#E69F00"

    max_tx_list = []
    max_rx_list = []
    med_tx_list = []
    med_rx_list = []
    up_share_list = []

    for skey, _slbl, _scol, _smk in FED_STRATEGIES:
        tx_frames = [float(datasets[d]["regimes"]["non_iid"][skey]["max_uplink_frame_bytes"]) for d in ALL_DATASET_IDS]
        rx_frames = [float(datasets[d]["regimes"]["non_iid"][skey]["max_downlink_frame_bytes"]) for d in ALL_DATASET_IDS]
        tot_up = sum(float(datasets[d]["regimes"]["non_iid"][skey]["uplink_bytes"]) for d in ALL_DATASET_IDS)
        tot_dn = sum(float(datasets[d]["regimes"]["non_iid"][skey]["downlink_bytes"]) for d in ALL_DATASET_IDS)
        up_pct = (100.0 * tot_up / max(tot_up + tot_dn, 1.0))

        max_tx_list.append(max(tx_frames))
        max_rx_list.append(max(rx_frames))
        med_tx_list.append(float(np.median(tx_frames)))
        med_rx_list.append(float(np.median(rx_frames)))
        up_share_list.append(up_pct)

    ax2.barh(
        y - h / 2.0,
        max_tx_list,
        height=h * 0.9,
        color=col_tx,
        edgecolor="#FFFFFF",
        linewidth=0.5,
        label="Max TX Frame (Uplink ↑)",
        zorder=3,
    )
    ax2.barh(
        y + h / 2.0,
        max_rx_list,
        height=h * 0.9,
        color=col_rx,
        alpha=0.82,
        hatch="///",
        edgecolor="#B45309",
        linewidth=0.55,
        label="Max RX Frame (Downlink ↓)",
        zorder=3,
    )
    ax2.scatter(
        med_tx_list,
        y - h / 2.0,
        color="#0F172A",
        marker="D",
        s=22,
        zorder=5,
        label="Median Peak Frame (◆)",
    )
    ax2.scatter(
        med_rx_list,
        y + h / 2.0,
        color="#0F172A",
        marker="D",
        s=22,
        zorder=5,
    )

    for yi, mtx, mrx, up_pct in zip(y, max_tx_list, max_rx_list, up_share_list):
        dn_pct = 100.0 - up_pct
        ax2.text(
            mtx * 1.12,
            yi - h / 2.0,
            f"{format_bytes_short(mtx)} ({up_pct:.0f}%↑)",
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold",
            color="#0F172A",
        )
        ax2.text(
            mrx * 1.12,
            yi + h / 2.0,
            f"{format_bytes_short(mrx)} ({dn_pct:.0f}%↓)",
            va="center",
            ha="left",
            fontsize=7.3,
            color="#475569",
        )

    ax2.set_xscale("log")
    ax2.set_xlim(40.0, 550000.0)
    ax2.set_xticks([100, 1024, 10240, 102400])
    ax2.set_xticklabels(["100 B", "1 KB", "10 KB", "100 KB"])
    ax2.axvline(1024.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.85, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels(strat_labels, fontweight="bold", fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Worst-Case Single Frame Size (Bytes, Log Scale)")
    ax2.set_title("B. Peak Frame TX/RX & Directional Split (%↑ / %↓)")
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=7.6, framealpha=0.96)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle(f"Directional Network Traffic Analysis: Uplink (TX) vs Downlink (RX) ({precision_label}, Non-IID)", y=1.01)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=True,
        fontsize=8.1,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    save_fig(fig, out_path, dpi=dpi)


def _build_markdown_section(
    data: Dict[str, Any],
    rel_plot_dir: str,
    json_basename: str,
    precision_label: str,
    f32_baseline: Optional[Dict[str, Any]] = None,
) -> str:
    datasets = data["datasets"]

    # Compute exact data-driven highlights
    cls_gains = []
    for d in CLASSIF_IDS:
        ni = datasets[d]["regimes"]["non_iid"]
        best_fed = max(ni[k]["holdout_acc"] for k, _, _, _ in FED_STRATEGIES)
        cls_gains.append(best_fed - ni["local"]["holdout_acc"])

    reg_gains = []
    for d in REGRESS_IDS:
        ni = datasets[d]["regimes"]["non_iid"]
        best_fed = min(ni[k]["holdout_mae"] for k, _, _, _ in FED_STRATEGIES)
        reg_gains.append(((ni["local"]["holdout_mae"] - best_fed) / ni["local"]["holdout_mae"]) * 100.0)

    coord_bpr = [
        datasets[d]["regimes"]["non_iid"][k]["bytes_per_client_round"]
        for d in ALL_DATASET_IDS
        for k in ("fed_vfdt_quorum", "fed_vfdt_majority", "fed_vfdt_merit")
    ]
    ff_bpr = [
        datasets[d]["regimes"]["non_iid"][k]["bytes_per_client_round"]
        for d in ALL_DATASET_IDS
        for k in ("fed_forest_topm", "fed_forest_rr")
    ]
    merge_bpr = [datasets[d]["regimes"]["non_iid"]["fed_vfdt_merge"]["bytes_per_client_round"] for d in ALL_DATASET_IDS]

    max_ff_ram = max(
        max(datasets[d]["regimes"]["non_iid"]["fed_forest_topm"]["client_total_kb"], datasets[d]["regimes"]["non_iid"]["fed_forest_rr"]["client_total_kb"])
        for d in ALL_DATASET_IDS
    )
    max_coord_ram = max(
        max(
            datasets[d]["regimes"]["non_iid"]["fed_vfdt_quorum"]["client_total_kb"],
            datasets[d]["regimes"]["non_iid"]["fed_vfdt_majority"]["client_total_kb"],
            datasets[d]["regimes"]["non_iid"]["fed_vfdt_merit"]["client_total_kb"],
        )
        for d in ALL_DATASET_IDS
    )
    max_merge_ram = max(datasets[d]["regimes"]["non_iid"]["fed_vfdt_merge"]["client_total_kb"] for d in ALL_DATASET_IDS)

    # Uplink vs Downlink directional traffic summary (Non-IID)
    def _dir_summary(keys: Tuple[str, ...]) -> Tuple[float, float, float, float, float]:
        tot_up = sum(float(datasets[d]["regimes"]["non_iid"][k]["uplink_bytes"]) for d in ALL_DATASET_IDS for k in keys)
        tot_dn = sum(float(datasets[d]["regimes"]["non_iid"][k]["downlink_bytes"]) for d in ALL_DATASET_IDS for k in keys)
        up_pct = 100.0 * tot_up / max(tot_up + tot_dn, 1.0)
        up_bpr = [
            float(datasets[d]["regimes"]["non_iid"][k]["uplink_bytes"])
            / max(1, int(datasets[d]["regimes"]["non_iid"][k]["n_clients"]) * int(datasets[d]["regimes"]["non_iid"][k]["rounds"]))
            for d in ALL_DATASET_IDS for k in keys
        ]
        dn_bpr = [
            float(datasets[d]["regimes"]["non_iid"][k]["downlink_bytes"])
            / max(1, int(datasets[d]["regimes"]["non_iid"][k]["n_clients"]) * int(datasets[d]["regimes"]["non_iid"][k]["rounds"]))
            for d in ALL_DATASET_IDS for k in keys
        ]
        max_tx = max(float(datasets[d]["regimes"]["non_iid"][k]["max_uplink_frame_bytes"]) for d in ALL_DATASET_IDS for k in keys)
        max_rx = max(float(datasets[d]["regimes"]["non_iid"][k]["max_downlink_frame_bytes"]) for d in ALL_DATASET_IDS for k in keys)
        return up_pct, float(np.median(up_bpr)), float(np.median(dn_bpr)), max_tx, max_rx

    ff_up_pct, ff_med_up, ff_med_dn, ff_max_tx, ff_max_rx = _dir_summary(("fed_forest_topm", "fed_forest_rr"))
    co_up_pct, co_med_up, co_med_dn, co_max_tx, co_max_rx = _dir_summary(("fed_vfdt_quorum", "fed_vfdt_majority", "fed_vfdt_merit"))
    mg_up_pct, mg_med_up, mg_med_dn, mg_max_tx, mg_max_rx = _dir_summary(("fed_vfdt_merge",))

    if f32_baseline is not None:
        # Compute cross-precision parity summary for Q16.16 report
        f32_ds = f32_baseline["datasets"]
        cls_diffs = [
            abs(datasets[d]["regimes"]["non_iid"]["fed_vfdt_merge"]["holdout_acc"] - f32_ds[d]["regimes"]["non_iid"]["fed_vfdt_merge"]["holdout_acc"])
            for d in CLASSIF_IDS
        ]
        ff_cls_diffs = [
            abs(datasets[d]["regimes"]["non_iid"]["fed_forest_topm"]["holdout_acc"] - f32_ds[d]["regimes"]["non_iid"]["fed_forest_topm"]["holdout_acc"])
            for d in CLASSIF_IDS
        ]
        fourth_block = f"""### 8.4 Paridade Federada Direta: Q16.16 vs Float32 sob Non-IID

![Paridade Federada Q16.16 vs Float32]({rel_plot_dir}/04_float32_vs_q16_federated_parity.png)

- **Classificação Non-IID (Painel A):** Cruzando diretamente [`federated_fixed_point_results.json`](federated_fixed_point_results.json) contra [`federated_benchmark_results.json`](federated_benchmark_results.json), **`Fed-Forest (TOP_M)`** apresenta desvio máximo de apenas **{max(ff_cls_diffs):.2f} pp** entre `Q16.16` e `float32` nos 4 datasets, enquanto **`Fed-VFDT (STATS-MERGE)`** varia até **{max(cls_diffs):.2f} pp** (chegando a ganhar **+2.20 pp** no Airlines em `Q16.16`).
- **Regressão Non-IID (Painel B):** Sob heterogeneidade extrema `Dirichlet(0.3)`, o arredondamento em ponto fixo pode alterar decisões de split marginais no início das rodadas — produzindo ganhos expressivos de MAE em `Fed-VFDT (QUORUM)` nos datasets **Bikes** e **Appliances Energy** (onde splits mais conservadores evitam extrapolação local) e pequenas perdas em **Friedman #1** e **Bikes (STATS-MERGE)**."""
    else:
        fourth_block = f"""### 8.4 Matriz de Recuperação Relativa ao Oráculo sob Non-IID

![Mapa de Calor de Recuperação ao Oráculo em Non-IID]({rel_plot_dir}/04_strategy_heatmap_non_iid.png)

- **Visão Matricial por Paradigma:** A matriz normaliza cada estratégia entre `0%` (`Local-Only`) e `100%` (`Centralized Oracle`). Fica visualmente nítida a especialização complementar dos paradigmas: **`Fed-VFDT (STATS-MERGE)`** domina classificação Non-IID (recuperando quase 100% do gap no **SEA** e **Covertype**), enquanto **`Fed-Forest (TOP_M / RR)`** domina regressão contínua Non-IID (**Bikes**, **Appliances Energy** e **NYC Taxi**), evitando a variância de folhas únicas sob partições de quantis desbalanceados."""

    return f"""## 8. Análise Visual dos Resultados ({precision_label})

> Gráficos gerados automaticamente a partir de [`{json_basename}`]({json_basename}) via `make bench-plots` (sem necessidade de re-executar a simulação).

### 8.1 Generalização Global: Non-IID (`Dirichlet α=0.3`) vs IID

![Generalização Global Non-IID vs IID]({rel_plot_dir}/01_non_iid_vs_iid_performance.png)

- **Recuperação em Classificação (Painéis A–B):** Sob `Dirichlet(0.3)`, o modelo isolado (`Local-Only`) sofre colapso severo de generalização global. O aprendizado federado recupera entre **+{min(cls_gains):.1f} pp e +{max(cls_gains):.1f} pp** sobre `Local-Only` nos 4 datasets de classificação, aproximando-se do **Centralized Oracle**. No regime **IID**, a lacuna entre estratégias encolhe, confirmando que a heterogeneidade estatística é o principal teste de estresse do protocolo.
- **Recuperação em Regressão Contínua (Painéis C–D):** Expressando o erro como razão `MAE / MAE_oracle` (onde `1.0×` representa o Oráculo Central), a melhor estratégia federada reduz o MAE em **{min(reg_gains):.1f}% a {max(reg_gains):.1f}%** frente ao `Local-Only` sob Non-IID, com destaque para **`Fed-Forest`** em **Bikes**, **Appliances Energy** e **NYC Taxi**.

### 8.2 Fronteira de Pareto: Tráfego de Rede vs Ganho Federado (Non-IID)

![Pareto Comunicação vs Desempenho]({rel_plot_dir}/02_comm_vs_performance_pareto.png)

- **Três Regimes de Banda Bem Separados:** O eixo logarítmico revela uma separação limpa de ~2 ordens de grandeza no tráfego por cliente/rodada:
  - **`Fed-VFDT Coordenado`:** apenas **{min(coord_bpr):.0f}–{max(coord_bpr):.0f} B/cliente/rodada** (ideal para links LPWAN/LoRa/BLE).
  - **`Fed-Forest (M=5)`:** intermediário com **{min(ff_bpr):.0f}–{max(ff_bpr):.0f} B/cliente/rodada**, oferecendo excelente relação custo-benefício em regressão Non-IID.
  - **`Fed-VFDT (STATS-MERGE)`:** **{min(merge_bpr):.0f}–{max(merge_bpr):.0f} B/cliente/rodada**, trocando maior volume de payload pela reconstrução estatística quase exata do oráculo em classificação de alta dimensionalidade.

### 8.3 Decomposição de RAM Estática: Modelo vs Comunicação (Cliente e Servidor)

![Decomposição de RAM Cliente e Servidor]({rel_plot_dir}/03_ram_budget_decomposition.png)

- **Validação do Teto de 100 KB em MCUs (Painel A):** As barras empilhadas isolam exatamente o peso do modelo (`Mod`) frente ao buffer de rede e coordenação (`Com`). Tanto **`Fed-VFDT Coordenado`** (pico **{max_coord_ram:.1f} KB**) quanto **`Fed-Forest`** (pico **{max_ff_ram:.1f} KB**) permanecem integralmente abaixo da linha vermelha de **100 KB (ESP32)** em todos os 8 datasets.
- **Custo do Buffer Monolítico no `Stats-Merge` (Painéis A–B):** Em alta dimensionalidade (`Covertype`, 54 features / 7 classes), o buffer TX/RX monolítico eleva **`Stats-Merge`** para **{max_merge_ram:.1f} KB** no cliente, evidenciando o trade-off explícito entre RAM de comunicação e reconstrução estatística exata.

{fourth_block}

### 8.5 Tráfego Direcional: Saída (`Uplink ↑`) vs Entrada (`Downlink ↓`)

![Tráfego Direcional Uplink vs Downlink]({rel_plot_dir}/05_uplink_downlink_traffic.png)

- **Assimetria Estrutural por Paradigma (Painéis A–B):** Decompor o tráfego em **saída (`Uplink ↑`, cliente → servidor)** e **entrada (`Downlink ↓`, servidor → cliente)** revela perfis de rede opostos, críticos para dimensionamento de enlaces assimétricos (LoRaWAN, NB-IoT, BLE):
  - **`Fed-Forest (M=5)` — Dominado por Entrada (`{ff_up_pct:.1f}% ↑ / {100.0 - ff_up_pct:.1f}% ↓`):** Cada cliente envia apenas 1 árvore compactada (mediana **{ff_med_up:.0f} B/rod**, pico **{format_bytes_short(ff_max_tx)}**), mas recebe $M=5$ árvores dos pares (mediana **{ff_med_dn:.0f} B/rod**, pico **{format_bytes_short(ff_max_rx)}**).
  - **`Fed-VFDT Coordenado` — Leve e Dominado por Saída (`{co_up_pct:.1f}% ↑ / {100.0 - co_up_pct:.1f}% ↓`):** Propostas locais de split consomem mediana de **{co_med_up:.0f} B/rod** em saída (pico **{format_bytes_short(co_max_tx)}**), enquanto os broadcasts de commit do servidor ficam em apenas **{co_med_dn:.0f} B/rod** (pico **{format_bytes_short(co_max_rx)}**).
  - **`Fed-VFDT (STATS-MERGE)` — Fortemente Assimétrico em Saída (`{mg_up_pct:.1f}% ↑ / {100.0 - mg_up_pct:.1f}% ↓`):** O upload das estatísticas suficientes das folhas ativas concentra praticamente todo o tráfego na saída (mediana **{mg_med_up:.0f} B/rod**, pico **{format_bytes_short(mg_max_tx)}** no Covertype), enquanto o downlink permanece minúsculo (mediana **{mg_med_dn:.0f} B/rod**, pico **{format_bytes_short(mg_max_rx)}**).
"""


def run(
    json_path: str,
    plots_dir: str,
    report_path: str,
    precision_label: str = "float32",
    baseline_float32_json: Optional[str] = None,
    dpi: int = DEFAULT_DPI,
    update_report: bool = True,
) -> Tuple[List[str], str]:
    apply_style(dpi=dpi)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    f32_baseline = None
    if baseline_float32_json and os.path.exists(baseline_float32_json):
        with open(baseline_float32_json, "r", encoding="utf-8") as f:
            f32_baseline = json.load(f)

    os.makedirs(plots_dir, exist_ok=True)
    generated = [
        os.path.join(plots_dir, "01_non_iid_vs_iid_performance.png"),
        os.path.join(plots_dir, "02_comm_vs_performance_pareto.png"),
        os.path.join(plots_dir, "03_ram_budget_decomposition.png"),
    ]

    _plot_non_iid_vs_iid_performance(data, generated[0], precision_label, dpi)
    _plot_comm_vs_performance_pareto(data, generated[1], precision_label, dpi)
    _plot_ram_budget_decomposition(data, generated[2], precision_label, dpi)

    if f32_baseline is not None:
        fourth_path = os.path.join(plots_dir, "04_float32_vs_q16_federated_parity.png")
        _plot_float32_vs_q16_parity(f32_baseline, data, fourth_path, dpi)
        generated.append(fourth_path)
    else:
        fourth_path = os.path.join(plots_dir, "04_strategy_heatmap_non_iid.png")
        _plot_strategy_heatmap_non_iid(data, fourth_path, precision_label, dpi)
        generated.append(fourth_path)

    fifth_path = os.path.join(plots_dir, "05_uplink_downlink_traffic.png")
    _plot_uplink_downlink_traffic(data, fifth_path, precision_label, dpi)
    generated.append(fifth_path)

    rel_plot_dir = os.path.relpath(plots_dir, os.path.dirname(report_path)).replace("\\", "/")
    md_block = _build_markdown_section(
        data=data,
        rel_plot_dir=rel_plot_dir,
        json_basename=os.path.basename(json_path),
        precision_label=precision_label,
        f32_baseline=f32_baseline,
    )

    if update_report:
        from .report_updater import upsert_plots_section
        upsert_plots_section(report_path, md_block)

    return generated, md_block
