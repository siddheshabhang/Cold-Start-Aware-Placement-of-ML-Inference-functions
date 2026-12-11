#!/usr/bin/env python3
"""
scripts/plot_phase2.py
──────────────────────
Generates publication-grade 300-DPI IEEE figures (PNG + PDF) strictly matching
all revised tables (Items 1, 2, 3, 4, 5):
  - fig1_cold_start_breakdown.{png,pdf}   (Table II: mimalloc crun/runc/containerd, Wasmtime AOT/JIT, ORT C++ Slim & Python)
  - fig2_warm_vs_memory.{png,pdf}         (Table III: Warm inference + /proc Warm & Cold RSS — NO "WASI-NN" mislabeling!)
  - fig3_azure_tail_latency_5modes.{png,pdf} (Table IV: 10-seed Multi-Function Real Azure Trace, Student-t 95% CI)
  - fig4_azure_cdf_and_coldrate.{png,pdf} (Table IV: 20,000-req/mode Empirical CDF + Cold-Start Rate)
  - fig5_budget_sweep.{png,pdf}           (Item 2 & 4: Memory Budget Sweep 150/250/400/1000 MB incl. musl-default)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR  = PROJECT_ROOT / "benchmark/results"
PHASE2_DIR   = RESULTS_DIR / "phase2"
PLOTS_DIR    = PROJECT_ROOT / "benchmark/plots"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

MODE_ORDER = [
    "all-wasm",
    "all-container",
    "all-container-musl",
    "keep-warm-container",
    "hybrid-no-ewma",
    "hybrid-ewma",
]
MODE_LABELS = {
    "all-wasm": "All-WASM\n(AOT+SIMD)",
    "all-container": "All-OCI\n(mimalloc)",
    "all-container-musl": "All-OCI\n(musl)",
    "keep-warm-container": "Keep-Warm\nOCI (LRU)",
    "hybrid-no-ewma": "Hybrid\n(No EWMA)",
    "hybrid-ewma": "Hybrid\n(EWMA)",
}
MODE_COLORS = {
    "all-wasm": "#0072B2",
    "all-container": "#D55E00",
    "all-container-musl": "#8C564B",
    "keep-warm-container": "#CC79A7",
    "hybrid-no-ewma": "#E69F00",
    "hybrid-ewma": "#009E73",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    paper_fig_dir = PROJECT_ROOT / "paper/figures"
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = PLOTS_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        if ext == "pdf":
            fig.savefig(paper_fig_dir / f"{stem}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {PLOTS_DIR / (stem + '.png')} (+ .pdf & paper/figures/{stem}.pdf)")


def plot_gate1_figures() -> None:
    g1_path = RESULTS_DIR / "gate1_results.json"
    ctr_path = RESULTS_DIR / "gate1_containerd.json"
    ort_py_path = RESULTS_DIR / "gate1_ort_container.json"
    ort_cpp_path = RESULTS_DIR / "gate1_ort_cpp.json"
    if not g1_path.exists():
        print("  Skipping Gate 1 figures (gate1_results.json missing)")
        return

    g1 = json.loads(g1_path.read_text())
    ctr = json.loads(ctr_path.read_text()) if ctr_path.exists() else {}
    ort_py = json.loads(ort_py_path.read_text()) if ort_py_path.exists() else {}
    ort_cpp = json.loads(ort_cpp_path.read_text()) if ort_cpp_path.exists() else {}

    # Figure 1: Stacked Cold-Start Breakdown matching Table II
    rows = [
        ("Direct crun\n(mimalloc)", g1["cold_start"]["oci_crun"]),
        ("Direct runc\n(mimalloc)", g1["cold_start"]["oci_runc"]),
        ("Wasmtime AOT\n(+simd128)", g1["cold_start"]["wasm_simd128_aot"]),
    ]
    if "cold_start" in ctr and "containerd_runc" in ctr["cold_start"]:
        rows.append(("containerd+runc\n(mimalloc)", ctr["cold_start"]["containerd_runc"]))
    if "cold_start" in ort_cpp and "containerd_ort_cpp_1t" in ort_cpp["cold_start"]:
        rows.append(("containerd+runc\n(ORT C++ Slim)", ort_cpp["cold_start"]["containerd_ort_cpp_1t"]))
    rows.append(("Wasmtime JIT\n(.wasm)", g1["cold_start"]["wasm_nosimd_jit"]))
    if "cold_start" in ort_py and "containerd_ort_1t" in ort_py["cold_start"]:
        rows.append(("containerd+runc\n(ORT Python)", ort_py["cold_start"]["containerd_ort_1t"]))

    labels = [r[0] for r in rows]
    init_ms = [r[1]["runtime_init_ms"]["mean"] for r in rows]
    load_ms = [r[1]["model_load_ms"]["mean"] for r in rows]
    tot_ci  = [r[1]["total_cold_ms"]["ci95"] for r in rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.bar(x, init_ms, 0.56, label="Runtime / Container / Interpreter Init", color="#0072B2", edgecolor="black", linewidth=0.6)
    ax.bar(x, load_ms, 0.56, bottom=init_ms, yerr=tot_ci, capsize=3.5, label="ONNX Model Load (14.2 MB)",
           color="#E69F00", edgecolor="black", linewidth=0.6)
    for i, (im, lm, ci) in enumerate(zip(init_ms, load_ms, tot_ci)):
        ax.text(i, im + lm + ci + 18, f"{im+lm:.0f} ms", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Cold-Start Latency (ms)")
    ax.set_title("Linux Cold-Start Breakdown (n = 30, Mean ± 95% Student-t CI)")
    ax.set_ylim(0, max(i + l + c for i, l, c in zip(init_ms, load_ms, tot_ci)) * 1.18)
    ax.legend(frameon=True, facecolor="white", loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig1_cold_start_breakdown")

    # Figure 2: Warm Inference (n=50) & Kernel /proc RSS (Warm + Cold) — NO WASI-NN mislabeling!
    w_items = [
        ("WASM\n(no SIMD)", g1["warm_inference"]["wasm_nosimd"]["inference_ms"]["mean"], g1["warm_inference"]["wasm_nosimd"]["inference_ms"]["ci95"], g1["warm_inference"]["wasm_nosimd"]["rss_mb"], "#56B4E9"),
        ("WASM\n(+simd128)", g1["warm_inference"]["wasm_simd128"]["inference_ms"]["mean"], g1["warm_inference"]["wasm_simd128"]["inference_ms"]["ci95"], g1["warm_inference"]["wasm_simd128"]["rss_mb"], "#0072B2"),
        ("crun\n(mimalloc)", g1["warm_inference"]["oci_crun"]["inference_ms"]["mean"], g1["warm_inference"]["oci_crun"]["inference_ms"]["ci95"], g1["warm_inference"]["oci_crun"]["rss_mb"], "#D55E00"),
    ]
    if "warm_inference" in ort_cpp and "containerd_ort_cpp_1t" in ort_cpp["warm_inference"]:
        c1 = ort_cpp["warm_inference"]["containerd_ort_cpp_1t"]
        c4 = ort_cpp["warm_inference"]["containerd_ort_cpp_4t"]
        w_items.append(("ORT C++ 1T\n(Slim OCI)", c1["inference_ms"]["mean"], c1["inference_ms"]["ci95"], c1["rss_mb"], "#009E73"))
        w_items.append(("ORT C++ 4T\n(Slim OCI)", c4["inference_ms"]["mean"], c4["inference_ms"]["ci95"], c4["rss_mb"], "#006644"))
    elif "warm_inference" in ort_py and "containerd_ort_1t" in ort_py["warm_inference"]:
        p1 = ort_py["warm_inference"]["containerd_ort_1t"]
        p4 = ort_py["warm_inference"]["containerd_ort_4t"]
        w_items.append(("ORT Py 1T\n(Native OCI)", p1["inference_ms"]["mean"], p1["inference_ms"]["ci95"], p1["rss_mb"], "#009E73"))
        w_items.append(("ORT Py 4T\n(Native OCI)", p4["inference_ms"]["mean"], p4["inference_ms"]["ci95"], p4["rss_mb"], "#006644"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
    wx = np.arange(len(w_items))
    w_lbls = [i[0] for i in w_items]
    w_means = [i[1] for i in w_items]
    w_cis = [i[2] for i in w_items]
    w_rss = [i[3] for i in w_items]
    w_cols = [i[4] for i in w_items]

    ax1.bar(wx, w_means, 0.55, yerr=w_cis, capsize=3, color=w_cols, edgecolor="black", linewidth=0.6)
    for i, (m, c) in enumerate(zip(w_means, w_cis)):
        ax1.text(i, m + c + 15, f"{m:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(wx)
    ax1.set_xticklabels(w_lbls, fontsize=7.8)
    ax1.set_ylabel("Warm Inference Latency (ms)")
    ax1.set_title("(a) Warm Inference (n = 50, Real Tensor)")
    ax1.set_ylim(0, max(w_means) * 1.18)

    ax2.bar(wx, w_rss, 0.55, color=w_cols, edgecolor="black", linewidth=0.6)
    for i, r in enumerate(w_rss):
        ax2.text(i, r + 2.2, f"{r:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(wx)
    ax2.set_xticklabels(w_lbls, fontsize=7.8)
    ax2.set_ylabel("Warm Resident Set Size (/proc RSS, MB)")
    ax2.set_title("(b) Per-Worker Warm Memory Footprint")
    ax2.set_ylim(0, max(w_rss) * 1.18)

    fig.tight_layout()
    save_fig(fig, "fig2_warm_vs_memory")


def plot_phase2_figures() -> None:
    sum_path = PHASE2_DIR / "phase2_summary.json"
    if not sum_path.exists():
        print("  Skipping Phase 2 figures (phase2_summary.json missing)")
        return

    data = json.loads(sum_path.read_text())
    agg = data["aggregated"]
    modes = [m for m in MODE_ORDER if m in agg]
    seeds = data["config"]["seeds"]

    # Figure 3: Grouped p50 / p95 / p99 Latency Across All Policies (10 Seeds, Student-t CI)
    x = np.arange(len(modes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    for offset, (key, lbl, color) in zip(
        [-w, 0.0, w],
        [("p50_ms", "p50 (Median)", "#0072B2"), ("p95_ms", "p95", "#E69F00"), ("p99_ms", "p99 (Tail)", "#D55E00")],
    ):
        means = [agg[m][key]["mean"] for m in modes]
        cis = [agg[m][key]["ci95"] for m in modes]
        bars = ax.bar(x + offset, means, w, yerr=cis, capsize=3, label=lbl, color=color, edgecolor="black", linewidth=0.6)
        for bar, m, c in zip(bars, means, cis):
            ax.text(bar.get_x() + bar.get_width() / 2, m + c + 35, f"{m:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([MODE_LABELS[m] for m in modes])
    ax.set_ylabel("End-to-End Request Latency (ms)")
    ax.set_title(f"Multi-Function Real Azure Trace Latency ({len(seeds)} Seeds, Mean ± 95% Student-t CI, Real Tensor)")
    ax.set_ylim(0, max(agg[m]["p99_ms"]["mean"] + agg[m]["p99_ms"]["ci95"] for m in modes) * 1.15)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    save_fig(fig, "fig3_azure_tail_latency_5modes")

    # Figure 4: (a) Empirical Latency CDF & (b) Cold-Start Rate (%)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
    for m in modes:
        lats = []
        for s in seeds:
            csv_p = PHASE2_DIR / f"{m}_seed{s}.csv"
            if csv_p.exists():
                with csv_p.open("r", newline="") as f:
                    for row in csv.DictReader(f):
                        lats.append(float(row["total_latency_ms"]))
        if lats:
            lats.sort()
            y = np.arange(1, len(lats) + 1) / len(lats)
            ax1.plot(lats, y, label=MODE_LABELS[m].replace("\n", " "), color=MODE_COLORS[m], linewidth=1.6)
    ax1.set_xlabel("End-to-End Latency (ms)")
    ax1.set_ylabel("Empirical CDF")
    ax1.set_title(f"(a) End-to-End Latency CDF ({len(seeds)} Seeds)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.4)

    cold_means = [agg[m]["cold_rate_pct"]["mean"] for m in modes]
    cold_cis = [agg[m]["cold_rate_pct"]["ci95"] for m in modes]
    ax2.bar(x, cold_means, 0.55, yerr=cold_cis, capsize=3, color=[MODE_COLORS[m] for m in modes], edgecolor="black", linewidth=0.6)
    for i, (cm, cc) in enumerate(zip(cold_means, cold_cis)):
        ax2.text(i, cm + cc + 1.0, f"{cm:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODE_LABELS[m] for m in modes], fontsize=7.4)
    ax2.set_ylabel("Cold-Start Rate (%)")
    ax2.set_title("(b) Cold-Start Rate (Mean ± 95% Student-t CI)")
    ax2.set_ylim(0, max(cold_means + [10.0]) * 1.22)

    fig.tight_layout()
    save_fig(fig, "fig4_azure_cdf_and_coldrate")


def plot_budget_sweep() -> None:
    sweep_path = PHASE2_DIR / "budget_sweep_summary.json"
    if not sweep_path.exists():
        print("  Skipping Fig 5 (budget_sweep_summary.json not yet generated)")
        return

    data = json.loads(sweep_path.read_text())
    budgets = data["budgets_mb"]
    sw = data["budget_sweep"]
    modes = [m for m in MODE_ORDER if m in sw[str(budgets[0])]]
    markers = {"all-wasm": "o", "all-container": "s", "all-container-musl": "^", "keep-warm-container": "D", "hybrid-no-ewma": "v", "hybrid-ewma": "P"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for m in modes:
        c_y = [sw[str(b)][m]["cold_rate_pct"]["mean"] for b in budgets]
        c_e = [sw[str(b)][m]["cold_rate_pct"]["ci95"] for b in budgets]
        p_y = [sw[str(b)][m]["p95_ms"]["mean"] for b in budgets]
        p_e = [sw[str(b)][m]["p95_ms"]["ci95"] for b in budgets]
        lbl = MODE_LABELS[m].replace("\n", " ")
        ax1.errorbar(budgets, c_y, yerr=c_e, marker=markers[m], capsize=3, linewidth=1.6, label=lbl, color=MODE_COLORS[m])
        ax2.errorbar(budgets, p_y, yerr=p_e, marker=markers[m], capsize=3, linewidth=1.6, label=lbl, color=MODE_COLORS[m])

    ax1.set_xlabel("Worker Memory Budget (MB)")
    ax1.set_ylabel("Cold-Start Rate (%)")
    ax1.set_title("(a) Cold-Start Rate vs. Memory Budget")
    ax1.set_xticks(budgets)
    ax1.legend(frameon=True, facecolor="white", fontsize=7.2)

    ax2.set_xlabel("Worker Memory Budget (MB)")
    ax2.set_ylabel("p95 Latency (ms)")
    ax2.set_title("(b) p95 Latency vs. Memory Budget")
    ax2.set_xticks(budgets)
    ax2.legend(frameon=True, facecolor="white", fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig5_budget_sweep")


def main() -> None:
    print(">>> Generating IEEE figures (300 DPI PNG + PDF)...")
    plot_gate1_figures()
    plot_phase2_figures()
    plot_budget_sweep()
    print(">>> Done.")


if __name__ == "__main__":
    main()
