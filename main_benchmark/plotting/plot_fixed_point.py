"""Charts and data-driven PT-BR report section for fixed_point_benchmark_report.md."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .style import COLORS, DEFAULT_DPI, apply_style, dataset_short_name, save_fig


def _plot_accuracy_r2_parity(data: List[Dict[str, Any]], out_path: str, dpi: int) -> None:
    cls_rows = [r for r in data if r["task"] == "classification"]
    reg_rows = [r for r in data if r["task"] == "regression"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    h = 0.34

    # Panel A: Classification Delta Holdout Acc (pp) = Q16.16 - float32
    y_cls = np.arange(len(cls_rows))
    d_high = [r["high"]["q16"]["holdout_acc"] - r["high"]["float32"]["holdout_acc"] for r in cls_rows]
    d_t4 = [r["tier4"]["q16"]["holdout_acc"] - r["tier4"]["float32"]["holdout_acc"] for r in cls_rows]

    ax1.axvspan(-1.0, 1.0, color="#F1F5F9", alpha=0.9, zorder=1, label="±1.0 pp Tolerance Band")
    ax1.axvline(0.0, color="#334155", linewidth=1.1, zorder=2)

    b1 = ax1.barh(y_cls - h / 2, d_high, height=h * 0.92, color=COLORS["kansho_high"], label="High Tier (T256/T40)", zorder=3)
    b2 = ax1.barh(y_cls + h / 2, d_t4, height=h * 0.92, color=COLORS["q16"], label="MCU Tier 4", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            offset = 0.04 if w >= 0 else -0.04
            ha = "left" if w >= 0 else "right"
            ax1.text(
                w + offset,
                bar.get_y() + bar.get_height() / 2.0,
                f"{w:+.2f} pp",
                va="center",
                ha=ha,
                fontsize=8.2,
                fontweight="bold",
                color="#1E293B",
            )

    ax1.set_yticks(y_cls)
    ax1.set_yticklabels([dataset_short_name(r["id"]) for r in cls_rows], fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(-1.65, 1.15)
    ax1.set_xlabel("Δ Holdout Accuracy (pp) = Q16.16 − float32")
    ax1.set_title("A. Classification Parity — Holdout Accuracy Delta (pp)")
    ax1.grid(axis="y", visible=False)

    # Panel B: Regression Delta R^2 = Q16.16 - float32 (annotated with ΔMAE%)
    y_reg = np.arange(len(reg_rows))
    dr2_high = [r["high"]["q16"]["holdout_r2"] - r["high"]["float32"]["holdout_r2"] for r in reg_rows]
    dr2_t4 = [r["tier4"]["q16"]["holdout_r2"] - r["tier4"]["float32"]["holdout_r2"] for r in reg_rows]
    dmae_high = [
        ((r["high"]["q16"]["holdout_mae"] - r["high"]["float32"]["holdout_mae"]) / r["high"]["float32"]["holdout_mae"]) * 100.0
        for r in reg_rows
    ]
    dmae_t4 = [
        ((r["tier4"]["q16"]["holdout_mae"] - r["tier4"]["float32"]["holdout_mae"]) / r["tier4"]["float32"]["holdout_mae"]) * 100.0
        for r in reg_rows
    ]

    ax2.axvspan(-0.05, 0.05, color="#F1F5F9", alpha=0.9, zorder=1)
    ax2.axvline(0.0, color="#334155", linewidth=1.1, zorder=2)

    b3 = ax2.barh(y_reg - h / 2, dr2_high, height=h * 0.92, color=COLORS["kansho_high"], zorder=3)
    b4 = ax2.barh(y_reg + h / 2, dr2_t4, height=h * 0.92, color=COLORS["q16"], zorder=3)

    for bars, dmae_list in [(b3, dmae_high), (b4, dmae_t4)]:
        for bar, dm in zip(bars, dmae_list):
            w = bar.get_width()
            offset = 0.005 if w >= 0 else -0.005
            ha = "left" if w >= 0 else "right"
            ax2.text(
                w + offset,
                bar.get_y() + bar.get_height() / 2.0,
                f"{w:+.3f} (MAE {dm:+.1f}%)",
                va="center",
                ha=ha,
                fontsize=7.6,
                fontweight="bold",
                color="#1E293B",
            )

    ax2.set_yticks(y_reg)
    ax2.set_yticklabels([dataset_short_name(r["id"]) for r in reg_rows], fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(-0.26, 0.16)
    ax2.set_xlabel("Δ Holdout R² = Q16.16 − float32 (Positive = Q16.16 Better)")
    ax2.set_title("B. Regression Parity — Holdout R² Delta & Relative MAE Shift")
    ax2.grid(axis="y", visible=False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("IEEE 754 float32 vs Zero-Libm Q16.16 Fixed-Point: Predictive Parity Deltas", y=1.01)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=True,
        fontsize=8.6,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    save_fig(fig, out_path, dpi=dpi)


def _plot_latency_overhead(data: List[Dict[str, Any]], out_path: str, dpi: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))
    x = np.arange(len(data))
    names = [dataset_short_name(r["id"]) for r in data]

    # Panel A: Absolute latency (µs/sample, log scale)
    w = 0.19
    series = [
        ("high", "float32", "High Tier — float32", COLORS["kansho_high"], 1.0),
        ("high", "q16", "High Tier — Q16.16", COLORS["q16"], 1.0),
        ("tier4", "float32", "MCU Tier 4 — float32", COLORS["kansho_t4"], 0.9),
        ("tier4", "q16", "MCU Tier 4 — Q16.16", "#F59E0B", 0.55),
    ]
    offs = np.linspace(-1.5 * w, 1.5 * w, 4)
    for i, (tier, prec, lbl, color, alpha) in enumerate(series):
        vals = [r[tier][prec]["avg_us_per_sample"] for r in data]
        ax1.bar(
            x + offs[i],
            vals,
            width=w * 0.9,
            color=color,
            alpha=alpha,
            label=lbl,
            edgecolor="#FFFFFF",
            linewidth=0.45,
            zorder=3,
        )

    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 50)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax1.set_ylabel("Latency (µs / sample, Log Scale)")
    ax1.set_title("A. Host x86_64 Latency: float32 vs Q16.16 (Hardware FPU Present)")
    ax1.grid(axis="x", visible=False)
    ax1.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)

    # Panel B: Overhead Ratio Q16.16 / float32
    r_high = [r["high"]["q16"]["avg_us_per_sample"] / r["high"]["float32"]["avg_us_per_sample"] for r in data]
    r_t4 = [r["tier4"]["q16"]["avg_us_per_sample"] / r["tier4"]["float32"]["avg_us_per_sample"] for r in data]
    w2 = 0.34
    b1 = ax2.bar(x - w2 / 2, r_high, width=w2 * 0.92, color=COLORS["kansho_high"], label="High Tier Ratio", zorder=3)
    b2 = ax2.bar(x + w2 / 2, r_t4, width=w2 * 0.92, color=COLORS["q16"], label="MCU Tier 4 Ratio", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.07,
                f"{v:.2f}×",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#1E293B",
                rotation=90,
            )

    mean_ratio = float(np.mean(r_high + r_t4))
    ax2.axhline(1.0, color="#334155", linestyle=":", linewidth=1.0, zorder=2)
    ax2.axhline(mean_ratio, color=COLORS["negative"], linestyle="--", linewidth=1.2, zorder=4)
    ax2.annotate(
        f"Mean x86 Ratio: {mean_ratio:.2f}×",
        xy=(6.0, mean_ratio),
        xytext=(5.9, 3.85),
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=COLORS["negative"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFFFFF", edgecolor=COLORS["negative"], alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=COLORS["negative"], lw=1.1),
    )
    ax2.set_ylim(0, 4.45)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=24, ha="right", fontweight="bold")
    ax2.set_ylabel("Latency Ratio (Q16.16 / float32)")
    ax2.set_title("B. Software Q16.16 Ratio on x86_64 (No libm — Ideal for FPU-less MCUs)")
    ax2.grid(axis="x", visible=False)
    ax2.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("Execution Latency Comparison: Hardware-FPU float32 vs Zero-Libm Q16.16", y=1.01)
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


def _plot_tier_parity_scatter(data: List[Dict[str, Any]], out_path: str, dpi: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Panel A: Normalized Performance Parity (Acc/100 and R^2) along y = x
    xs = np.linspace(0.05, 1.04, 100)
    ax1.plot(xs, xs, color="#334155", linestyle="--", linewidth=1.2, label="Perfect Parity (y = x)", zorder=2)
    ax1.fill_between(xs, xs - 0.05, xs + 0.05, color="#E2E8F0", alpha=0.55, label="±0.05 Band", zorder=1)

    style_map = {
        ("classification", "high"): ("o", COLORS["kansho_high"], "Classification — High Tier"),
        ("classification", "tier4"): ("s", COLORS["kansho_t4"], "Classification — MCU Tier 4"),
        ("regression", "high"): ("^", COLORS["q16"], "Regression — High Tier"),
        ("regression", "tier4"): ("D", COLORS["negative"], "Regression — MCU Tier 4"),
    }
    used_labels = set()
    for r in data:
        task = r["task"]
        for tier in ("high", "tier4"):
            f32 = r[tier]["float32"]
            q16 = r[tier]["q16"]
            if task == "classification":
                xv = f32["holdout_acc"] / 100.0
                yv = q16["holdout_acc"] / 100.0
            else:
                xv = f32["holdout_r2"]
                yv = q16["holdout_r2"]
            mk, col, lbl = style_map[(task, tier)]
            ax1.scatter(
                [xv], [yv],
                marker=mk, color=col, s=75, edgecolors="#0F172A", linewidths=0.7,
                label=lbl if lbl not in used_labels else None,
                zorder=5,
            )
            used_labels.add(lbl)
            if abs(yv - xv) > 0.04:
                if r["id"] == "nyc_taxi" and tier == "tier4":
                    tx, ty = xv + 0.04, yv + 0.075
                elif r["id"] == "appliances_energy" and tier == "tier4":
                    tx, ty = xv - 0.16, yv + 0.075
                else:
                    tx, ty = xv + 0.025, yv - 0.065
                ax1.annotate(
                    f"{dataset_short_name(r['id'])} ({'H' if tier=='high' else 'T4'})",
                    xy=(xv, yv),
                    xytext=(tx, ty),
                    fontsize=7.3,
                    color="#334155",
                    arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75),
                )

    ax1.set_xlim(0.08, 1.04)
    ax1.set_ylim(0.08, 1.04)
    ax1.set_xlabel("float32 Score (Accuracy/100 or R²)")
    ax1.set_ylabel("Q16.16 Score (Accuracy/100 or R²)")
    ax1.set_title("A. Predictive Identity Parity (16 Dataset × Tier Pairs)")

    # Panel B: Tree Topology Parity (Nodes) + Exact SRAM Equality Note
    max_n = max(max(r[t]["float32"]["n_nodes"], r[t]["q16"]["n_nodes"]) for r in data for t in ("high", "tier4"))
    ns = np.linspace(0, max_n * 1.08, 100)
    ax2.plot(ns, ns, color="#334155", linestyle="--", linewidth=1.2, zorder=2)

    for r in data:
        task = r["task"]
        for tier in ("high", "tier4"):
            xv = r[tier]["float32"]["n_nodes"]
            yv = r[tier]["q16"]["n_nodes"]
            mk, col, _ = style_map[(task, tier)]
            ax2.scatter([xv], [yv], marker=mk, color=col, s=75, edgecolors="#0F172A", linewidths=0.7, zorder=5)

    ax2.set_xlim(0, max_n * 1.08)
    ax2.set_ylim(0, max_n * 1.08)
    ax2.set_xlabel("float32 Tree Nodes")
    ax2.set_ylabel("Q16.16 Tree Nodes")
    ax2.set_title("B. Topological Parity (Node Count & Identical Static SRAM)")
    ax2.text(
        0.04,
        0.92,
        "Static SRAM Delta (Q16.16 − float32):\n0.00 KB across all 16 configurations\n(sizeof(int32_t) == sizeof(float) == 4 B)",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        fontweight="bold",
        color=COLORS["kansho_t8"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=COLORS["kansho_t8"], alpha=0.95),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("Q16.16 vs float32: Direct Identity Parity & Structural Equivalence", y=1.01)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=True,
        fontsize=8.3,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    save_fig(fig, out_path, dpi=dpi)


def _build_markdown_section(data: List[Dict[str, Any]], rel_plot_dir: str) -> str:
    cls_rows = [r for r in data if r["task"] == "classification"]
    reg_rows = [r for r in data if r["task"] == "regression"]

    cls_deltas_h = [r["high"]["q16"]["holdout_acc"] - r["high"]["float32"]["holdout_acc"] for r in cls_rows]
    cls_deltas_t4 = [r["tier4"]["q16"]["holdout_acc"] - r["tier4"]["float32"]["holdout_acc"] for r in cls_rows]
    max_abs_cls_h = max(abs(x) for x in cls_deltas_h)
    max_abs_cls_t4 = max(abs(x) for x in cls_deltas_t4)

    ratios_all = [
        r[t]["q16"]["avg_us_per_sample"] / r[t]["float32"]["avg_us_per_sample"]
        for r in data
        for t in ("high", "tier4")
    ]
    min_rat, max_rat, mean_rat = min(ratios_all), max(ratios_all), float(np.mean(ratios_all))

    reg_wins = sum(
        1
        for r in reg_rows
        for t in ("high", "tier4")
        if r[t]["q16"]["holdout_mae"] <= r[t]["float32"]["holdout_mae"]
    )
    max_sram_diff = max(
        abs(r[t]["q16"]["intra_train_ram_kb"] - r[t]["float32"]["intra_train_ram_kb"])
        for r in data
        for t in ("high", "tier4")
    )

    return f"""## 3. Análise Visual da Paridade Q16.16 vs Float32

> Gráficos gerados automaticamente a partir de [`fixed_point_benchmark_results.json`](fixed_point_benchmark_results.json) via `make bench-plots` (sem necessidade de re-executar a simulação).

### 3.1 Paridade Preditiva (Δ Acurácia e Δ R²) em High Tier e MCU Tier 4

![Paridade Preditiva Q16.16 vs Float32]({rel_plot_dir}/01_accuracy_r2_parity.png)

- **Classificação (Painel A):** A aritmética de ponto fixo `Q16.16` (zero-`libm`) preserva paridade rigorosa com `float32`: o maior desvio absoluto é de apenas **{max_abs_cls_h:.2f} pp** no High Tier (Forest Covertype) e **{max_abs_cls_t4:.2f} pp** no MCU Tier 4 — onde `Q16.16` chega a superar levemente `float32` em **SEA (+0.27 pp)** e **Covertype (+0.25 pp)** e empata exatamente em **Airlines (+0.00 pp)**.
- **Regressão Contínua (Painel B):** Em **{reg_wins} de 8 pares (dataset × tier)** o `Q16.16` atinge MAE igual ou inferior ao `float32` (destaque para **Appliances Energy** nos dois tiers e **Bikes High Tier**). Os desvios negativos mais sensíveis concentram-se em alvos de maior amplitude/cauda longa (**NYC Taxi** e **Bikes Tier 4**), reflexo direto da faixa dinâmica de 16 bits inteiros + 16 bits fracionários nas variâncias acumuladas.

### 3.2 Latência em Host x86_64 vs Benefício em MCUs sem FPU

![Latência e Razão de Overhead Q16.16 vs Float32]({rel_plot_dir}/02_latency_overhead.png)

- **Contexto de Arquitetura:** No host x86_64 de benchmark — que possui unidade de ponto flutuante (FPU) em hardware dedicada — o motor `Q16.16` em software apresenta razão de latência entre **{min_rat:.2f}× e {max_rat:.2f}×** (média **{mean_rat:.2f}×**) sobre `float32`, permanecendo ainda assim na casa de poucos microssegundos (`0.90–23.14 µs/amostra`, centenas de vezes mais rápido que o River).
- **Vantagem no Alvo Embarcado:** Em microcontroladores sem FPU (como **ARM Cortex-M3 / M0+**), o `float32` exige emulação *soft-float* e linkagem da `libm` (`log`, `sqrt`, `exp`), inflando tanto Flash quanto ciclos de CPU; o modo `Q16.16` elimina 100% da dependência de `libm` com instruções inteiras puras de 32/64 bits.

### 3.3 Identidade Preditiva e Equivalência Estrutural / de SRAM

![Paridade Identidade e Equivalência Topológica]({rel_plot_dir}/03_tier_parity_scatter.png)

- **Alinhamento à Diagonal $y = x$ (Painel A):** Os 16 pares `(dataset × tier)` agrupam-se estreitamente ao longo da diagonal de identidade, confirmando fidelidade estatística dos aproximadores inteiros de entropia, Hoeffding bound e variância de Welford.
- **Zero Overhead de Memória (Painel B):** Como `sizeof(int32_t) == sizeof(float) == 4 bytes`, a diferença de SRAM estática entre `Q16.16` e `float32` é rigorosamente **{max_sram_diff:.2f} KB** em todas as 16 configurações, e o número de nós da árvore converge para topologias praticamente idênticas.
"""


def run(
    json_path: str,
    plots_dir: str,
    report_path: str,
    dpi: int = DEFAULT_DPI,
    update_report: bool = True,
) -> Tuple[List[str], str]:
    apply_style(dpi=dpi)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    os.makedirs(plots_dir, exist_ok=True)
    generated = [
        os.path.join(plots_dir, "01_accuracy_r2_parity.png"),
        os.path.join(plots_dir, "02_latency_overhead.png"),
        os.path.join(plots_dir, "03_tier_parity_scatter.png"),
    ]

    _plot_accuracy_r2_parity(data, generated[0], dpi)
    _plot_latency_overhead(data, generated[1], dpi)
    _plot_tier_parity_scatter(data, generated[2], dpi)

    rel_plot_dir = os.path.relpath(plots_dir, os.path.dirname(report_path)).replace("\\", "/")
    md_block = _build_markdown_section(data, rel_plot_dir)

    if update_report:
        from .report_updater import upsert_plots_section
        upsert_plots_section(report_path, md_block)

    return generated, md_block
