#!/usr/bin/env python3
"""Standalone PNG chart generator for all main_benchmark reports.

Reads existing JSON result files in main_benchmark/ without re-running any
C11 / River / Scikit-Learn simulation, generates publication-grade PNG charts
under main_benchmark/plots/<suite>/, and idempotently updates the managed
<!-- PLOTS:START --> ... <!-- PLOTS:END --> section in each Markdown report.

Usage:
    ./.venv/bin/python main_benchmark/generate_plots.py
    ./.venv/bin/python main_benchmark/generate_plots.py --suite main,fixed
    ./.venv/bin/python main_benchmark/generate_plots.py --dpi 300 --no-update-reports
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from plotting import DEFAULT_DPI, plot_emulation, plot_federated, plot_fixed_point, plot_hyperparam, plot_main


SUITE_ORDER = [
    "main",
    "fixed",
    "federated",
    "federated-fixed",
    "hyperparam",
    "cortex-m3",
    "cortex-m3-fixed",
    "esp32",
]
EMULATION_SUITES = ["cortex-m3", "cortex-m3-fixed", "esp32"]


def _suite_runners(base_dir: str, plots_root: str, dpi: int, update_reports: bool) -> Dict[str, Callable[[], Tuple[List[str], str]]]:
    f32_fed_json = os.path.join(base_dir, "federated_benchmark_results.json")
    return {
        "main": lambda: plot_main.run(
            json_path=os.path.join(base_dir, "main_benchmark_report_results.json"),
            plots_dir=os.path.join(plots_root, "main"),
            report_path=os.path.join(base_dir, "main_benchmark_report.md"),
            dpi=dpi,
            update_report=update_reports,
        ),
        "fixed": lambda: plot_fixed_point.run(
            json_path=os.path.join(base_dir, "fixed_point_benchmark_results.json"),
            plots_dir=os.path.join(plots_root, "fixed_point"),
            report_path=os.path.join(base_dir, "fixed_point_benchmark_report.md"),
            dpi=dpi,
            update_report=update_reports,
        ),
        "federated": lambda: plot_federated.run(
            json_path=f32_fed_json,
            plots_dir=os.path.join(plots_root, "federated"),
            report_path=os.path.join(base_dir, "federated_benchmark_report.md"),
            precision_label="float32",
            baseline_float32_json=None,
            dpi=dpi,
            update_report=update_reports,
        ),
        "federated-fixed": lambda: plot_federated.run(
            json_path=os.path.join(base_dir, "federated_fixed_point_results.json"),
            plots_dir=os.path.join(plots_root, "federated_fixed_point"),
            report_path=os.path.join(base_dir, "federated_fixed_point_report.md"),
            precision_label="Q16.16 Fixed-Point",
            baseline_float32_json=f32_fed_json,
            dpi=dpi,
            update_report=update_reports,
        ),
        "hyperparam": lambda: plot_hyperparam.run(
            json_path=os.path.join(base_dir, "hyperparam_results.json"),
            plots_dir=os.path.join(plots_root, "hyperparam"),
            report_path=os.path.join(base_dir, "hyperparam_report.md"),
            dpi=dpi,
            update_report=update_reports,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate PNG charts and update Markdown reports from existing main_benchmark JSON results."
    )
    parser.add_argument(
        "--suite",
        default="all",
        help=(
            "Comma-separated suites to generate: all, main, fixed, federated, "
            "federated-fixed, hyperparam, emulation, cortex-m3, cortex-m3-fixed, esp32 "
            "(default: all)."
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help=f"Output PNG resolution in DPI (default: {DEFAULT_DPI}).",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(SCRIPT_DIR, "plots"),
        help="Root directory for generated PNG files (default: main_benchmark/plots).",
    )
    parser.add_argument(
        "--no-update-reports",
        action="store_true",
        help="Generate PNG files only without modifying *_report.md files.",
    )
    args = parser.parse_args()

    raw = [s.strip().lower() for s in args.suite.split(",") if s.strip()]
    if "all" in raw:
        selected = list(SUITE_ORDER)
    else:
        expanded: List[str] = []
        for s in raw:
            if s == "emulation":
                for es in EMULATION_SUITES:
                    if es not in expanded:
                        expanded.append(es)
            elif s in SUITE_ORDER:
                if s not in expanded:
                    expanded.append(s)
            else:
                print(
                    f"[ERROR] Unknown suite(s): {s}. Valid choices: {', '.join(SUITE_ORDER + ['emulation'])}",
                    file=sys.stderr,
                )
                return 2
        selected = expanded

    update_reports = not args.no_update_reports
    runners = _suite_runners(SCRIPT_DIR, args.output_dir, args.dpi, update_reports)
    repo_root = os.path.dirname(SCRIPT_DIR)

    t0 = time.perf_counter()
    total_pngs = 0
    seen_pngs = set()
    print("=" * 78)
    print(f" KANSHO BENCHMARK & EMULATION PLOT GENERATOR (DPI={args.dpi}, update_reports={update_reports})")
    print(f" Suites: {', '.join(selected)}")
    print("=" * 78)

    main_selected = [s for s in selected if s in runners]
    emu_selected = [s for s in selected if s in EMULATION_SUITES]

    for suite in main_selected:
        ts = time.perf_counter()
        pngs, _ = runners[suite]()
        dt = time.perf_counter() - ts
        for p in pngs:
            seen_pngs.add(os.path.abspath(p))
        print(f"\n[✔] Suite '{suite}' ({len(pngs)} PNGs in {dt:.2f}s):")
        for p in pngs:
            size_kb = os.path.getsize(p) / 1024.0
            rel = os.path.relpath(p, repo_root)
            print(f"    - {rel:<62} ({size_kb:6.1f} KB)")

    if emu_selected:
        ts = time.perf_counter()
        emu_out = plot_emulation.run_all_emulation(
            repo_root=repo_root,
            selected_suites=emu_selected,
            dpi=args.dpi,
            update_report=update_reports,
        )
        dt = time.perf_counter() - ts
        for suite in emu_selected:
            pngs = emu_out.get(suite, [])
            for p in pngs:
                seen_pngs.add(os.path.abspath(p))
            print(f"\n[✔] Suite '{suite}' ({len(pngs)} PNGs, batch {dt:.2f}s):")
            for p in pngs:
                size_kb = os.path.getsize(p) / 1024.0
                rel = os.path.relpath(p, repo_root)
                print(f"    - {rel:<62} ({size_kb:6.1f} KB)")

    total_pngs = len(seen_pngs)
    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f" Done: generated {total_pngs} unique PNG charts across {len(selected)} suite(s) in {elapsed:.2f}s.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
