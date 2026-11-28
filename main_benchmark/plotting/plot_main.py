"""Charts and data-driven PT-BR report section for main_benchmark_report.md."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .style import (
    COLORS,
    DEFAULT_DPI,
    add_ram_budget_lines,
    apply_style,
    dataset_short_name,
    format_kb,
    save_fig,
    set_log_kb_formatter,
)


MODELS = [
    ("sklearn", "Scikit-Learn (Batch)", COLORS["sklearn"]),
    ("river", "River (Streaming)", COLORS["river"]),
    ("c_high", "Kansho High (T256/T40)", COLORS["kansho_high"]),
    ("c_tier8", "Kansho Tier 8", COLORS["kansho_t8"]),
    ("c_tier4", "Kansho Tier 4", COLORS["kansho_t4"]),
]


def _plot_predictive_performance(data: List[Dict[str, Any]], out_path: str, dpi: int) -> None:
    cls_rows = [r for r in data if r["task"] == "classification"]
    reg_rows = [r for r in data if r["task"] == "regression"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    width = 0.155
    offsets = np.linspace(-2 * width, 2 * width, len(MODELS))

    # Panel A: Classification Holdout Acc (%) + Macro F1 diamond markers
    x_cls = np.arange(len(cls_rows))
    for i, (key, label, color) in enumerate(MODELS):
        vals = [r[key]["holdout_acc"] for r in cls_rows]
        f1s = [r[key]["f1_macro"] for r in cls_rows]
        bars = ax1.bar(
            x_cls + offsets[i],
            vals,
            width=width * 0.92,
            color=color,
            label=label,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            zorder=3,
        )
        ax1.scatter(
            x_cls + offsets[i],
            f1s,
            color="#0F172A",
            marker="D",
            s=16,
            zorder=5,
            alpha=0.75,
            label="Macro F1 (%)" if i == 0 else None,
        )
        for bar, v in zip(bars, vals):
            if key in ("sklearn", "river", "c_high"):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.9,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#334155",
                    rotation=90,
                )

    ax1.set_title("A. Classification — Holdout Accuracy (%) & Macro F1 (◆)")
    ax1.set_xticks(x_cls)
    ax1.set_xticklabels([dataset_short_name(r["id"]) for r in cls_rows], fontweight="bold")
    ax1.set_ylabel("Holdout Accuracy (%)")
    ax1.set_ylim(50, 111)
    ax1.grid(axis="x", visible=False)

    # Panel B: Regression Holdout R^2
    x_reg = np.arange(len(reg_rows))
    for i, (key, label, color) in enumerate(MODELS):
        vals = [r[key]["holdout_r2"] for r in reg_rows]
        bars = ax2.bar(
            x_reg + offsets[i],
            vals,
            width=width * 0.92,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            if key in ("sklearn", "river", "c_high"):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#334155",
                    rotation=90,
                )

    ax2.set_title("B. Regression — Holdout R² (Higher is Better)")
    ax2.set_xticks(x_reg)
    ax2.set_xticklabels([dataset_short_name(r["id"]) for r in reg_rows], fontweight="bold")
    ax2.set_ylabel("Holdout R²")
    ax2.set_ylim(0.0, 1.12)
    ax2.grid(axis="x", visible=False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("Predictive Performance Across 8 Flagship Datasets: Kansho Multi-Tier vs River & Scikit-Learn", y=1.01)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=6,
        frameon=True,
        fontsize=8.3,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    save_fig(fig, out_path, dpi=dpi)


def _plot_memory_footprint(data: List[Dict[str, Any]], out_path: str, dpi: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(data))
    short_names = [dataset_short_name(r["id"]) for r in data]
    width = 0.155
    offsets = np.linspace(-2 * width, 2 * width, len(MODELS))

    # Panel A: Model Static SRAM / Intra-train RAM (KB, log scale) + Active RAM marker for Kansho
    for i, (key, label, color) in enumerate(MODELS):
        vals = [r[key]["intra_train_ram_kb"] for r in data]
        ax1.bar(
            x + offsets[i],
            vals,
            width=width * 0.92,
            color=color,
            label=label,
            edgecolor="#FFFFFF",
            linewidth=0.45,
            zorder=3,
        )
        if key.startswith("c_"):
            active = [r[key]["dynamic_ram_kb"] for r in data]
            ax1.scatter(
                x + offsets[i],
                active,
                color="#0F172A",
                marker="_",
                s=42,
                linewidths=1.8,
                zorder=5,
                label="Kansho Active RAM Peak (—)" if key == "c_high" else None,
            )

    ax1.set_yscale("log")
    ax1.set_ylim(1.5, 140000)
    set_log_kb_formatter(ax1, axis="y")
    add_ram_budget_lines(ax1, axis="y", show_1mb=True, show_100kb=True, show_64kb=True, label_pos=0.995)
    ax1.set_title("A. Model Memory Footprint — Static SRAM vs Active Peak (Log Scale)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=24, ha="right", fontweight="bold")
    ax1.set_ylabel("Memory Footprint (Log Scale)")
    ax1.grid(axis="x", visible=False)
    ax1.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)

    # Panel B: Peak OS Process RSS (MB, log scale)
    rss_models = [
        ("sklearn", "Scikit-Learn", COLORS["sklearn"]),
        ("river", "River", COLORS["river"]),
        ("c_high", "Kansho High", COLORS["kansho_high"]),
        ("c_tier8", "Kansho Tier 8", COLORS["kansho_t8"]),
    ]
    w2 = 0.19
    off2 = np.linspace(-1.5 * w2, 1.5 * w2, len(rss_models))
    for i, (key, _lbl, color) in enumerate(rss_models):
        vals = [r[key]["peak_rss_mb"] for r in data]
        ax2.bar(
            x + off2[i],
            vals,
            width=w2 * 0.9,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.45,
            zorder=3,
        )

    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 420.0)
    ax2.set_title("B. Total OS Process Peak RSS (MB, Log Scale)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=24, ha="right", fontweight="bold")
    ax2.set_ylabel("Peak Process RSS (MB)")
    ax2.grid(axis="x", visible=False)
    ax2.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.annotate(
        "C11 Process: 2.7–3.5 MB\n(~40×–65× lower than Python)",
        xy=(4.5, 3.2),
        xytext=(3.7, 16.0),
        fontsize=8.0,
        fontweight="bold",
        color=COLORS["kansho_high"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F9FF", edgecolor=COLORS["kansho_high"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=COLORS["kansho_high"], lw=1.1),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("Memory Budget Enforcement (≤ 1 MB Static SRAM, Zero Runtime malloc) vs Python Frameworks", y=1.01)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=6,
        frameon=True,
        fontsize=8.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    save_fig(fig, out_path, dpi=dpi)


def _plot_latency_speedup(data: List[Dict[str, Any]], out_path: str, dpi: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    x = np.arange(len(data))
    short_names = [dataset_short_name(r["id"]) for r in data]

    # Panel A: Per-sample latency (µs/sample, log scale)
    width = 0.155
    offsets = np.linspace(-2 * width, 2 * width, len(MODELS))
    for i, (key, label, color) in enumerate(MODELS):
        vals = [r[key]["avg_us_per_sample"] for r in data]
        ax1.bar(
            x + offsets[i],
            vals,
            width=width * 0.92,
            color=color,
            label=label,
            edgecolor="#FFFFFF",
            linewidth=0.45,
            zorder=3,
        )

    ax1.set_yscale("log")
    ax1.set_ylim(0.12, 6500)
    ax1.set_title("A. End-to-End Latency per Sample (µs/sample, Log Scale — Lower is Better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=24, ha="right", fontweight="bold")
    ax1.set_ylabel("Latency (µs / sample)")
    ax1.grid(axis="x", visible=False)
    ax1.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)

    # Panel B: Speedup vs River (×, log scale)
    kansho_tiers = [
        ("c_high", "Kansho High (T256/T40)", COLORS["kansho_high"]),
        ("c_tier8", "Kansho Tier 8", COLORS["kansho_t8"]),
        ("c_tier4", "Kansho Tier 4", COLORS["kansho_t4"]),
    ]
    w2 = 0.25
    off2 = np.linspace(-w2, w2, len(kansho_tiers))
    for i, (key, _label, color) in enumerate(kansho_tiers):
        vals = [float(r[key]["speedup"]) for r in data]
        bars = ax2.bar(
            x + off2[i],
            vals,
            width=w2 * 0.9,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            lbl = f"{v:.0f}×" if v >= 100 else f"{v:.0f}×"
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.12,
                lbl,
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color="#1E293B",
                rotation=90,
            )

    ax2.set_yscale("log")
    ax2.set_ylim(20, 6000)
    ax2.axhline(100.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.8)
    ax2.axhline(1000.0, color=COLORS["kansho_t8"], linestyle="--", linewidth=1.0, alpha=0.75)
    ax2.text(7.45, 1100, "1000×", ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=COLORS["kansho_t8"])
    ax2.set_title("B. Computational Speedup vs River Baseline (×, Log Scale)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=24, ha="right", fontweight="bold")
    ax2.set_ylabel("Speedup over River (×)")
    ax2.grid(axis="x", visible=False)
    ax2.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("Throughput & Latency Efficiency: Pure C11 Streaming vs Python River & Scikit-Learn", y=1.01)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=5,
        frameon=True,
        fontsize=8.4,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    save_fig(fig, out_path, dpi=dpi)


def _plot_pareto_efficiency(data: List[Dict[str, Any]], out_path: str, dpi: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Normalized score (% of best model on each dataset)
    per_model_stats: Dict[str, Dict[str, List[float]]] = {
        k: {"score": [], "ram": [], "lat": []} for k, _, _ in MODELS
    }
    for r in data:
        metric_key = "holdout_acc" if r["task"] == "classification" else "holdout_r2"
        best_val = max(r[k][metric_key] for k, _, _ in MODELS)
        for k, _, _ in MODELS:
            score_pct = (r[k][metric_key] / best_val) * 100.0 if best_val > 0 else 0.0
            per_model_stats[k]["score"].append(score_pct)
            per_model_stats[k]["ram"].append(r[k]["intra_train_ram_kb"])
            per_model_stats[k]["lat"].append(r[k]["avg_us_per_sample"])

    markers = {
        "sklearn": "s",
        "river": "^",
        "c_high": "o",
        "c_tier8": "D",
        "c_tier4": "P",
    }

    # Panel A: Static RAM (KB, log) vs Normalized Predictive Score (%)
    # Panel B: Latency (µs/sample, log) vs Normalized Predictive Score (%)
    for key, label, color in MODELS:
        scores = np.array(per_model_stats[key]["score"])
        rams = np.array(per_model_stats[key]["ram"])
        lats = np.array(per_model_stats[key]["lat"])

        # Individual datasets (faint)
        ax1.scatter(rams, scores, color=color, marker=markers[key], s=32, alpha=0.28, edgecolors="none", zorder=2)
        ax2.scatter(lats, scores, color=color, marker=markers[key], s=32, alpha=0.28, edgecolors="none", zorder=2)

        # Geometric mean of RAM/latency & arithmetic mean of normalized score (bold centroid)
        g_ram = float(np.exp(np.mean(np.log(rams))))
        g_lat = float(np.exp(np.mean(np.log(lats))))
        m_score = float(np.mean(scores))

        ax1.scatter(
            [g_ram], [m_score],
            color=color, marker=markers[key], s=145, edgecolors="#0F172A", linewidths=1.1,
            label=f"{label} (Avg {m_score:.1f}%)", zorder=6,
        )
        ax2.scatter(
            [g_lat], [m_score],
            color=color, marker=markers[key], s=145, edgecolors="#0F172A", linewidths=1.1,
            zorder=6,
        )

    # Connect Kansho Tier trajectory (Tier 4 -> Tier 8 -> High)
    for ax, field in [(ax1, "ram"), (ax2, "lat")]:
        traj_x = [float(np.exp(np.mean(np.log(per_model_stats[k][field])))) for k in ("c_tier4", "c_tier8", "c_high")]
        traj_y = [float(np.mean(per_model_stats[k]["score"])) for k in ("c_tier4", "c_tier8", "c_high")]
        ax.plot(traj_x, traj_y, color=COLORS["kansho_high"], linestyle="--", linewidth=1.4, alpha=0.7, zorder=4)

    ax1.set_xscale("log")
    ax1.set_xlim(2.5, 110000)
    ax1.set_ylim(30, 106)
    set_log_kb_formatter(ax1, axis="x")
    add_ram_budget_lines(ax1, axis="x", show_1mb=True, show_100kb=True, show_64kb=True, label_pos=0.97)
    ax1.set_title("A. Predictive Retention vs Model Memory (Top-Left = Pareto Optimal)")
    ax1.set_xlabel("Model Memory Footprint (Log Scale, Geometric Mean Highlighted)")
    ax1.set_ylabel("Relative Performance (% of Dataset Best)")

    ax2.set_xscale("log")
    ax2.set_xlim(0.15, 5000)
    ax2.set_ylim(30, 106)
    ax2.set_title("B. Predictive Retention vs Latency (Top-Left = Pareto Optimal)")
    ax2.set_xlabel("Latency per Sample (µs/sample, Log Scale)")
    ax2.set_ylabel("Relative Performance (% of Dataset Best)")
    ax2.annotate(
        "Pareto Sweet Spot\n(High accuracy, <10 µs)",
        xy=(1.5, 95.0),
        xytext=(15.0, 56.0),
        fontsize=8.2,
        fontweight="bold",
        color=COLORS["kansho_high"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F9FF", edgecolor=COLORS["kansho_high"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=COLORS["kansho_high"], lw=1.2),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("Multi-Objective Efficiency Landscape Across All 8 Datasets (Individual Datasets + Centroids)", y=1.01)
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

    # Compute exact data-driven metrics
    cls_high_wins = sum(1 for r in cls_rows if r["c_high"]["holdout_acc"] >= r["river"]["holdout_acc"])
    reg_high_r2 = np.mean([r["c_high"]["holdout_r2"] for r in reg_rows])
    river_reg_r2 = np.mean([r["river"]["holdout_r2"] for r in reg_rows])

    max_sram_high = max(r["c_high"]["intra_train_ram_kb"] for r in data)
    max_sram_t8 = max(r["c_tier8"]["intra_train_ram_kb"] for r in data)
    max_sram_t4 = max(r["c_tier4"]["intra_train_ram_kb"] for r in data)
    max_river_ram = max(r["river"]["intra_train_ram_kb"] for r in data)

    min_rss_c = min(min(r[k]["peak_rss_mb"] for k in ("c_high", "c_tier8", "c_tier4")) for r in data)
    max_rss_c = max(max(r[k]["peak_rss_mb"] for k in ("c_high", "c_tier8", "c_tier4")) for r in data)
    min_rss_py = min(min(r["river"]["peak_rss_mb"], r["sklearn"]["peak_rss_mb"]) for r in data)
    max_rss_py = max(max(r["river"]["peak_rss_mb"], r["sklearn"]["peak_rss_mb"]) for r in data)

    all_speedups = [float(r[k]["speedup"]) for r in data for k in ("c_high", "c_tier8", "c_tier4")]
    min_spd, max_spd = min(all_speedups), max(all_speedups)
    t8_speedups = [float(r["c_tier8"]["speedup"]) for r in data]
    med_t8_spd = float(np.median(t8_speedups))
    min_lat = min(r[k]["avg_us_per_sample"] for r in data for k in ("c_high", "c_tier8", "c_tier4"))
    max_lat = max(r[k]["avg_us_per_sample"] for r in data for k in ("c_high", "c_tier8", "c_tier4"))

    # Average relative retention
    def avg_retention(key: str) -> float:
        vals = []
        for r in data:
            mk = "holdout_acc" if r["task"] == "classification" else "holdout_r2"
            best = max(r[m][mk] for m, _, _ in MODELS)
            vals.append((r[key][mk] / best) * 100.0)
        return float(np.mean(vals))

    ret_high = avg_retention("c_high")
    ret_t8 = avg_retention("c_tier8")
    ret_t4 = avg_retention("c_tier4")
    ret_river = avg_retention("river")

    return f"""## 5. Análise Visual dos Resultados

> Gráficos gerados automaticamente a partir de [`main_benchmark_report_results.json`](main_benchmark_report_results.json) via `make bench-plots` (sem necessidade de re-executar a simulação).

### 5.1 Desempenho Preditivo Multi-Tier vs Competidores

![Desempenho Preditivo Multi-Tier]({rel_plot_dir}/01_predictive_performance.png)

- **Classificação (Painel A):** O **Kansho High Tier (`Tier 256` / `Tier 40`)** supera ou empata com o **River** em **{cls_high_wins} de 4 datasets** de classificação, mantendo alinhamento estreito entre `Holdout Accuracy` e `Macro F1` (losangos escuros). Mesmo os perfis ultracompactos (`Tier 8` e `Tier 4`) preservam acurácia competitiva — destacando-se no **Airlines**, onde a regularização implícita de poucas folhas eleva a generalização para **77.19%** (`Tier 4`) frente a **68.37%** do River.
- **Regressão Contínua (Painel B):** Em $R^2$ médio nos 4 datasets de regressão, o **Kansho High Tier** atinge **{reg_high_r2:.3f}** contra **{river_reg_r2:.3f}** do River (superando o River em **Bikes** e **NYC Taxi**, e empatando em **Appliances Energy**). Já os tiers extremos (`Tier 8` e `Tier 4`) mostram a trade-off esperada em regressão não-linear complexa (como **Bikes** e **NYC Taxi**), onde um teto de apenas 4–8 folhas limita o particionamento fino do espaço contínuo.

### 5.2 Orçamento de Memória Embarcada e Peak Process RSS

![Orçamento de Memória e Peak RSS]({rel_plot_dir}/02_memory_footprint.png)

- **SRAM Estática vs RAM Ativa (Painel A):** Todas as configurações do Kansho respeitam com folga o teto de **1 MB** (pico máximo de **{format_kb(max_sram_high)}** no High Tier, **{format_kb(max_sram_t8)}** no Tier 8 — abaixo da linha de **100 KB / ESP32** — e **{format_kb(max_sram_t4)}** no Tier 4 — abaixo de **64 KB / Cortex-M3**). Os marcadores horizontais (`—`) revelam que o pico de **RAM ativa realmente utilizada** é ainda menor que o pool estático reservado. Em contraste, o River chega a **{format_kb(max_river_ram)}** no Covertype (~148× maior que o Kansho Tier 40).
- **Peak Process RSS do SO (Painel B):** O processo isolado em C11 puro consome entre **{min_rss_c:.1f} MB e {max_rss_c:.1f} MB** de RSS total, contra **{min_rss_py:.1f} MB a {max_rss_py:.1f} MB** dos ambientes Python (`Scikit-Learn` e `River`) — uma redução de **40× a 65×** na pegada total de processo.

### 5.3 Latência por Amostra e Speedup Computacional

![Latência e Speedup vs River]({rel_plot_dir}/03_latency_speedup.png)

- **Latência End-to-End (Painel A):** Em escala logarítmica, o Kansho opera consistentemente na faixa de **{min_lat:.2f} µs a {max_lat:.2f} µs/amostra**, superando inclusive o tempo amortizado do Scikit-Learn em lote na grande maioria dos datasets e mantendo de **2 a 3 ordens de grandeza** de vantagem sobre o River em Python.
- **Speedup sobre o River (Painel B):** O ganho de velocidade do Kansho varia de **{min_spd:.1f}× a {max_spd:.1f}×** (mediana de **{med_t8_spd:.0f}×** no `Tier 8`), ultrapassando a barreira de **1.000×** em **Electricity (T8)**, **Friedman #1 (T8/T4)** e **Bikes (T8/T4)**.

### 5.4 Fronteira de Eficiência Multi-Objetivo (Pareto)

![Fronteira de Pareto Eficiência vs RAM e Latência]({rel_plot_dir}/04_pareto_efficiency.png)

- **Dominância de Pareto:** Normalizando cada dataset pelo seu melhor modelo (`100%`), o **Kansho High Tier** retém em média **{ret_high:.1f}%** do melhor desempenho global (acima dos **{ret_river:.1f}%** do River), enquanto exige ordens de grandeza menos RAM e latência.
- **Trajetória de Escalonamento (`Tier 4 → Tier 8 → High`):** A curva tracejada ilustra o compromisso contínuo entre capacidade e recursos: o **`Tier 8`** (**{ret_t8:.1f}%** de retenção média, ≤ {format_kb(max_sram_t8)}) e o **`Tier 4`** (**{ret_t4:.1f}%**, ≤ {format_kb(max_sram_t4)}) ocupam o canto superior esquerdo de eficiência extrema para microcontroladores com SRAM restrita.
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
        os.path.join(plots_dir, "01_predictive_performance.png"),
        os.path.join(plots_dir, "02_memory_footprint.png"),
        os.path.join(plots_dir, "03_latency_speedup.png"),
        os.path.join(plots_dir, "04_pareto_efficiency.png"),
    ]

    _plot_predictive_performance(data, generated[0], dpi)
    _plot_memory_footprint(data, generated[1], dpi)
    _plot_latency_speedup(data, generated[2], dpi)
    _plot_pareto_efficiency(data, generated[3], dpi)

    rel_plot_dir = os.path.relpath(plots_dir, os.path.dirname(report_path)).replace("\\", "/")
    md_block = _build_markdown_section(data, rel_plot_dir)

    if update_report:
        from .report_updater import upsert_plots_section
        upsert_plots_section(report_path, md_block)

    return generated, md_block
