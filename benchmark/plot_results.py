#!/usr/bin/env python3
"""
benchmark/plot_results.py
─────────────────────────
Reads per-request CSV logs produced by Module 2 (/gateway) and generates
4 publication-ready IEEE plots (300 DPI PNG + vector PDF):

  1. plot1_cold_start_latency.{png,pdf}
     Cold-Start Latency (p50 & p99) across all-wasm, all-container, hybrid
  2. plot2_memory_footprint_density.{png,pdf}
     Per-Worker Memory Footprint (RSS MB) & Projected Max Instance Density
  3. plot3_throughput_steady_vs_bursty.{png,pdf}
     Burst Absorption Throughput vs. Sustained Steady-State Service Capacity
  4. plot4_tail_latency_p99.{png,pdf}
     End-to-End Tail Latency (p50 / p95 / p99) & Empirical Latency CDF

Requirements:
    pip3 install matplotlib numpy pandas

Usage:
    python3 benchmark/plot_results.py
    python3 benchmark/plot_results.py --results-dir benchmark/results --out-dir benchmark/plots
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "benchmark/results"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "benchmark/plots"

# Colorblind-safe Okabe-Ito / IEEE palette
MODE_ORDER = ["all-wasm", "all-container", "hybrid"]
MODE_LABELS = {
    "all-wasm": "All-WASM\n(Wasmtime)",
    "all-container": "All-Container\n(OCI Alpine)",
    "hybrid": "Hybrid\n(EWMA-Aware)",
}
MODE_SHORT = {
    "all-wasm": "All-WASM",
    "all-container": "All-Container",
    "hybrid": "Hybrid (Ours)",
}
MODE_COLORS = {
    "all-wasm": "#0072B2",      # IEEE blue
    "all-container": "#D55E00", # Vermilion / orange-red
    "hybrid": "#009E73",        # Bluish-green / teal
}


def configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "axes.axisbelow": True,
        }
    )


def load_data(results_dir: Path) -> tuple[pd.DataFrame, dict[str, dict]]:
    frames = []
    summaries: dict[str, dict] = {}

    for mode in MODE_ORDER:
        csv_file = results_dir / f"{mode}.csv"
        if csv_file.exists():
            df_m = pd.read_csv(csv_file)
            df_m["mode"] = mode
            frames.append(df_m)
        sum_file = results_dir / f"{mode}_summary.json"
        if sum_file.exists():
            summaries[mode] = json.loads(sum_file.read_text())

    if not frames:
        combined = results_dir / "all_modes.csv"
        if combined.exists():
            frames.append(pd.read_csv(combined))
        else:
            fallback = results_dir / "metrics.csv"
            if fallback.exists():
                frames.append(pd.read_csv(fallback))

    if not frames:
        raise FileNotFoundError(
            f"No benchmark CSV files found in {results_dir}. Run benchmark/run_experiment.py first."
        )

    df = pd.concat(frames, ignore_index=True)
    df["is_cold_start"] = df["is_cold_start"].astype(str).str.lower() == "true"
    df["total_latency_ms"] = pd.to_numeric(df["total_latency_ms"], errors="coerce")
    df["inference_latency_ms"] = pd.to_numeric(df["inference_latency_ms"], errors="coerce")
    df["worker_rss_mb"] = pd.to_numeric(df["worker_rss_mb"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["total_latency_ms", "inference_latency_ms"])
    return df, summaries


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"   ✅ Saved {png_path.name} & {pdf_path.name}")


# ── Plot 1: Cold-Start Latency (p50 & p99) ──────────────────────────────────
def plot_cold_start_latency(df: pd.DataFrame, modes: list[str], out_dir: Path) -> None:
    p50_vals, p99_vals, counts = [], [], []
    for m in modes:
        sub = df[(df["mode"] == m) & (df["is_cold_start"])]["total_latency_ms"]
        counts.append(len(sub))
        if len(sub) > 0:
            p50_vals.append(float(np.percentile(sub, 50)))
            p99_vals.append(float(np.percentile(sub, 99)))
        else:
            p50_vals.append(0.0)
            p99_vals.append(0.0)

    x = np.arange(len(modes))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    b1 = ax.bar(x - width / 2, p50_vals, width, label="Cold-Start p50", color="#0072B2", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + width / 2, p99_vals, width, label="Cold-Start p99", color="#D55E00", edgecolor="black", linewidth=0.6, hatch="//")

    pos_vals = [v for v in (p50_vals + p99_vals) if v > 0]
    use_log = bool(pos_vals) and (max(pos_vals) / max(min(pos_vals), 1.0) > 6.0)
    if use_log:
        ax.set_yscale("log")
        ax.set_ylim(top=max(pos_vals) * 2.4)
    else:
        ax.set_ylim(top=max(pos_vals + [100.0]) * 1.25)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                offset = h * 1.08 if use_log else h + max(pos_vals) * 0.02
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    offset,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

    xlabels = [f"{MODE_LABELS[m]}\n(n={c} cold)" for m, c in zip(modes, counts)]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Cold-Start End-to-End Latency (ms)" + (" [log]" if use_log else ""))
    ax.set_title("Cold-Start Latency Comparison Across Placement Modes")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    save_figure(fig, out_dir, "plot1_cold_start_latency")


# ── Plot 2: Memory Footprint & Instance Density ─────────────────────────────
def plot_memory_and_density(df: pd.DataFrame, out_dir: Path, budgets_gb: tuple[float, float] = (2.5, 4.0)) -> None:
    runtimes = [r for r in ["wasm", "container"] if (df["runtime_used"] == r).any()]
    if not runtimes:
        runtimes = sorted(df["runtime_used"].unique().tolist())

    rt_labels = {"wasm": "WASM\n(Wasmtime)", "container": "OCI Container\n(crun / Linux)"}
    rt_colors = {"wasm": "#0072B2", "container": "#D55E00"}

    mean_rss, peak_rss = [], []
    for r in runtimes:
        sub = df[df["runtime_used"] == r]["worker_rss_mb"]
        mean_rss.append(float(sub.mean()))
        peak_rss.append(float(sub.max()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.6))

    # Left panel: Mean & Peak per-worker RSS
    x = np.arange(len(runtimes))
    w = 0.34
    bars_mean = ax1.bar(
        x - w / 2, mean_rss, w, label="Mean RSS",
        color=[rt_colors.get(r, "#555") for r in runtimes], edgecolor="black", linewidth=0.6
    )
    bars_peak = ax1.bar(
        x + w / 2, peak_rss, w, label="Peak RSS",
        color=[rt_colors.get(r, "#555") for r in runtimes], alpha=0.55, edgecolor="black", linewidth=0.6, hatch=".."
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([rt_labels.get(r, r) for r in runtimes])
    ax1.set_ylabel("Per-Worker Memory Footprint (MB)")
    ax1.set_title("(a) Measured Worker RSS Footprint")
    ax1.set_ylim(0, max(peak_rss + [50.0]) * 1.25)
    ax1.legend(frameon=True, facecolor="white")

    for bars in (bars_mean, bars_peak):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + max(peak_rss) * 0.02,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    # Right panel: Projected max instance density on ARM64 edge RAM budgets
    b_x = np.arange(len(budgets_gb))
    bw = 0.34
    for idx, r in enumerate(runtimes):
        rss_val = max(mean_rss[idx], 1.0)
        densities = [int((b * 1024.0) // rss_val) for b in budgets_gb]
        offset = (idx - (len(runtimes) - 1) / 2) * bw
        bars = ax2.bar(
            b_x + offset,
            densities,
            bw,
            label=rt_labels.get(r, r).replace("\n", " "),
            color=rt_colors.get(r, "#555"),
            edgecolor="black",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax2.set_xticks(b_x)
    ax2.set_xticklabels([f"{b:.1f} GB Budget\n(Tight Edge Cap)" if i == 0 else f"{b:.1f} GB Budget\n(4 GB Edge Cap)" for i, b in enumerate(budgets_gb)])
    ax2.set_ylabel("Max Concurrent Instances (count)")
    ax2.set_title("(b) Projected Edge Instance Density")
    ax2.set_ylim(0, max(int((max(budgets_gb) * 1024.0) // max(min(mean_rss), 1.0)), 10) * 1.22)
    ax2.legend(frameon=True, facecolor="white")

    fig.tight_layout()
    save_figure(fig, out_dir, "plot2_memory_footprint_density")


# ── Plot 3: Throughput under Steady vs. Bursty Load ─────────────────────────
def compute_steady_and_burst_throughput(
    df: pd.DataFrame,
    summaries: dict[str, dict],
    modes: list[str],
    phases_meta: dict | None,
) -> tuple[list[float], list[float]]:
    """
    Returns (steady_capacity_rps, burst_absorption_rps) per mode:
      - Steady-state service throughput (req/s per warm worker) = 1000 / mean_steady_latency_ms
        Directly captures sustained execution efficiency (OCI 3.7x faster than WASM).
      - Bursty absorption throughput (req/s) = total_burst_reqs / sum(burst_drain_durations)
        Directly captures how fast each runtime absorbs sudden cold/flash spikes.
    """
    steady_rps_list = []
    burst_rps_list = []

    for m in modes:
        sub_df = df[df["mode"] == m]
        # 1. Steady-state per-worker throughput from warm/steady requests
        if m in summaries and "records" in summaries[m]:
            recs = [r for r in summaries[m]["records"] if r.get("status") == 200]
            steady_lats = [r["total_latency_ms"] for r in recs if r.get("phase") == "steady" and r.get("total_latency_ms")]
            if not steady_lats:
                steady_lats = sub_df[~sub_df["is_cold_start"]]["total_latency_ms"].tolist()
            mean_steady = float(np.mean(steady_lats)) if steady_lats else float(sub_df["total_latency_ms"].mean())
            steady_rps = 1000.0 / max(mean_steady, 1.0)

            # 2. Bursty absorption throughput across each contiguous burst window
            burst_recs = sorted(
                [r for r in recs if r.get("phase") == "bursty"],
                key=lambda r: r["sent_sec"],
            )
            if burst_recs:
                # Split into distinct burst episodes separated by > 4s gap
                episodes: list[list[dict]] = [[burst_recs[0]]]
                for r in burst_recs[1:]:
                    if r["sent_sec"] - episodes[-1][-1]["sent_sec"] > 4.0:
                        episodes.append([r])
                    else:
                        episodes[-1].append(r)
                total_reqs = 0
                total_drain_sec = 0.0
                for ep in episodes:
                    ep_start = min(r["sent_sec"] for r in ep)
                    ep_end = max(r["done_sec"] for r in ep)
                    total_reqs += len(ep)
                    total_drain_sec += max(ep_end - ep_start, 0.1)
                burst_rps = total_reqs / max(total_drain_sec, 0.1)
            else:
                burst_rps = 1000.0 / max(float(sub_df["total_latency_ms"].mean()), 1.0)
        else:
            # Fallback if only gateway CSV is provided (no summary JSON):
            warm = sub_df[~sub_df["is_cold_start"]]["total_latency_ms"]
            cold = sub_df[sub_df["is_cold_start"]]["total_latency_ms"]
            steady_rps = 1000.0 / max(float(warm.mean()) if len(warm) else float(sub_df["total_latency_ms"].mean()), 1.0)
            burst_rps = 1000.0 / max(float(cold.mean()) if len(cold) else float(sub_df["total_latency_ms"].mean()), 1.0)

        steady_rps_list.append(steady_rps)
        burst_rps_list.append(burst_rps)

    return steady_rps_list, burst_rps_list


def plot_throughput(
    df: pd.DataFrame,
    summaries: dict[str, dict],
    modes: list[str],
    phases_meta: dict | None,
    out_dir: Path,
) -> None:
    steady_rps, burst_rps = compute_steady_and_burst_throughput(df, summaries, modes, phases_meta)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.6))
    x = np.arange(len(modes))
    colors = [MODE_COLORS[m] for m in modes]

    # Left: Sustained Steady-State Service Throughput
    b1 = ax1.bar(x, steady_rps, 0.52, color=colors, edgecolor="black", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODE_LABELS[m] for m in modes])
    ax1.set_ylabel("Throughput (req/s per warm worker)")
    ax1.set_title("(a) Sustained Steady-State Throughput")
    ax1.set_ylim(0, max(steady_rps + [5.0]) * 1.25)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + max(steady_rps) * 0.025, f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Right: Bursty Spike Absorption Throughput
    b2 = ax2.bar(x, burst_rps, 0.52, color=colors, edgecolor="black", linewidth=0.6, hatch="//")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODE_LABELS[m] for m in modes])
    ax2.set_ylabel("Effective Burst Drain Rate (req/s)")
    ax2.set_title("(b) Bursty Spike Absorption Throughput")
    ax2.set_ylim(0, max(burst_rps + [5.0]) * 1.25)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(burst_rps) * 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    save_figure(fig, out_dir, "plot3_throughput_steady_vs_bursty")


# ── Plot 4: Tail Latency (p50 / p95 / p99) & Latency CDF ────────────────────
def plot_tail_latency_and_cdf(df: pd.DataFrame, modes: list[str], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.8))

    # Left panel: p50, p95, p99 grouped bar chart
    p50s, p95s, p99s = [], [], []
    for m in modes:
        vals = df[df["mode"] == m]["total_latency_ms"].to_numpy()
        p50s.append(float(np.percentile(vals, 50)))
        p95s.append(float(np.percentile(vals, 95)))
        p99s.append(float(np.percentile(vals, 99)))

    x = np.arange(len(modes))
    w = 0.25
    b50 = ax1.bar(x - w, p50s, w, label="p50 (Median)", color="#56B4E9", edgecolor="black", linewidth=0.5)
    b95 = ax1.bar(x, p95s, w, label="p95", color="#E69F00", edgecolor="black", linewidth=0.5)
    b99 = ax1.bar(x + w, p99s, w, label="p99 (Tail)", color="#D55E00", edgecolor="black", linewidth=0.5, hatch="//")

    all_q = [v for v in (p50s + p95s + p99s) if v > 0]
    use_log = bool(all_q) and (max(all_q) / max(min(all_q), 1.0) > 8.0)
    if use_log:
        ax1.set_yscale("log")
        ax1.set_ylim(top=max(all_q) * 2.5)
    else:
        ax1.set_ylim(top=max(all_q + [100.0]) * 1.25)

    for bars in (b50, b95, b99):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                y_pos = h * 1.08 if use_log else h + max(all_q) * 0.02
                ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([MODE_LABELS[m] for m in modes])
    ax1.set_ylabel("End-to-End Latency (ms)" + (" [log]" if use_log else ""))
    ax1.set_title("(a) End-to-End Latency Quantiles")
    ax1.legend(frameon=True, facecolor="white", loc="upper left")

    # Right panel: Empirical CDF
    linestyles = {"all-wasm": "-", "all-container": "--", "hybrid": "-."}
    for m in modes:
        vals = np.sort(df[df["mode"] == m]["total_latency_ms"].to_numpy())
        cdf = np.arange(1, len(vals) + 1) / len(vals) * 100.0
        ax2.plot(
            vals,
            cdf,
            label=MODE_SHORT[m],
            color=MODE_COLORS[m],
            linestyle=linestyles[m],
            linewidth=2.0,
        )

    ax2.set_xscale("log")
    ax2.axhline(50, color="gray", linestyle=":", linewidth=0.9, alpha=0.8)
    ax2.axhline(99, color="gray", linestyle=":", linewidth=0.9, alpha=0.8)
    ax2.text(ax2.get_xlim()[0] * 1.1 if ax2.get_xlim()[0] > 0 else 20, 51.5, "p50", fontsize=8, color="gray")
    ax2.text(ax2.get_xlim()[0] * 1.1 if ax2.get_xlim()[0] > 0 else 20, 94.0, "p99", fontsize=8, color="gray")
    ax2.set_xlabel("End-to-End Request Latency (ms, log scale)")
    ax2.set_ylabel("Cumulative Percentage (%)")
    ax2.set_ylim(0, 102)
    ax2.set_title("(b) Empirical Latency CDF")
    ax2.legend(frameon=True, facecolor="white", loc="lower right")

    fig.tight_layout()
    save_figure(fig, out_dir, "plot4_tail_latency_p99")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 4 publication-ready IEEE plots from benchmark CSV logs")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--phases-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    args = parser.parse_args()

    configure_ieee_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df, summaries = load_data(args.results_dir)
    modes = [m for m in MODE_ORDER if (df["mode"] == m).any()]
    if not modes:
        print("❌ No recognized mode rows found in CSV.", file=sys.stderr)
        sys.exit(1)

    phases_meta = None
    if args.phases_json and args.phases_json.exists():
        phases_meta = json.loads(args.phases_json.read_text())

    print(f"📊 Loaded {len(df)} request rows across modes: {', '.join(modes)}")
    plot_cold_start_latency(df, modes, args.out_dir)
    plot_memory_and_density(df, args.out_dir)
    plot_throughput(df, summaries, modes, phases_meta, args.out_dir)
    plot_tail_latency_and_cdf(df, modes, args.out_dir)
    print(f"\n🎉 All 4 IEEE plots saved in: {args.out_dir}")


if __name__ == "__main__":
    main()
