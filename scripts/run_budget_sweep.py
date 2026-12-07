#!/usr/bin/env python3
"""
scripts/run_budget_sweep.py
───────────────────────────
Addresses Dr. Thangaraju's Items 2, 3, 4, and 7 in one clean automated run:
  1. Generates 1,000-req / 300s (3.33 req/s — identical arrival rate to main trace)
     3-seed slices (`azure_sweep_15fn_seed{42,101,202}.csv`) from real Azure Day 1 CSV.
  2. Runs the Memory Budget Sweep across 150, 250, 400, and 1,000 MB for all 6 policies:
       all-wasm, all-container (mimalloc), all-container-musl (default musl),
       keep-warm-container, hybrid-no-ewma, hybrid-ewma
     with symmetric `--max-wasm 16 --max-oci 16` and live worker + pool RSS logging.
  3. Runs the EWMA prewarm threshold sweep (`r_prewarm = 1.5, 3.5, 5.0 req/s`) at 400 MB.
  4. Consolidates results into `benchmark/results/phase2/budget_sweep_summary.json`.

Usage (inside tmux on college Linux VM):
    sudo .venv/bin/python scripts/run_budget_sweep.py \
      --wasmtime-bin /home/iiitb/.wasmtime/bin/wasmtime
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR   = PROJECT_ROOT / "benchmark/traces"
PHASE2_DIR   = PROJECT_ROOT / "benchmark/results/phase2"
PYTHON_BIN   = PROJECT_ROOT / ".venv/bin/python"

SWEEP_MODES = [
    "all-wasm",
    "all-container",
    "all-container-musl",
    "keep-warm-container",
    "hybrid-no-ewma",
    "hybrid-ewma",
]


def ensure_sweep_traces(seeds: list[int], max_events: int = 1000, duration_sec: float = 300.0) -> None:
    """Create 1,000-req / 300s (3.33 req/s) slices from the existing 2,000-req / 600s Azure traces."""
    for seed in seeds:
        src = TRACES_DIR / f"azure_real_15fn_seed{seed}.csv"
        dst = TRACES_DIR / f"azure_sweep_15fn_seed{seed}.csv"
        if not src.exists():
            raise FileNotFoundError(f"Missing source trace {src}; run scripts/fetch_azure_traces.py first.")
        rows = []
        with src.open("r", newline="") as f:
            for r in csv.DictReader(f):
                t = float(r["offset_sec"])
                if t <= duration_sec and len(rows) < max_events:
                    rows.append((t, r["function_id"], r["phase"]))
        with dst.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["offset_sec", "function_id", "phase"])
            for t, fn_id, ph in rows:
                w.writerow([f"{t:.4f}", fn_id, ph])
        print(f"  Prepared sweep trace {dst.name}: {len(rows)} requests over {duration_sec:.0f}s")


def run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory budget (150/250/400/1000 MB) + EWMA sweep")
    parser.add_argument("--wasmtime-bin", default=str(Path.home() / ".wasmtime/bin/wasmtime"))
    parser.add_argument("--budgets", type=int, nargs="+", default=[150, 250, 400, 1000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    parser.add_argument("--ewma-rates", type=float, nargs="+", default=[1.5, 3.5, 5.0])
    parser.add_argument("--skip-ewma", action="store_true")
    args = parser.parse_args()

    ensure_sweep_traces(args.seeds)

    consolidated: dict = {
        "budgets_mb": args.budgets,
        "seeds": args.seeds,
        "budget_sweep": {},
        "ewma_sweep_400mb": {},
    }

    for budget in args.budgets:
        tag = f"sweep_mem{budget}"
        run_cmd([
            str(PYTHON_BIN), str(PROJECT_ROOT / "scripts/run_phase2_azure.py"),
            "--wasmtime-bin", args.wasmtime_bin,
            "--modes", *SWEEP_MODES,
            "--seeds", *[str(s) for s in args.seeds],
            "--trace-prefix", "azure_sweep_15fn",
            "--max-wasm", "16",
            "--max-oci", "16",
            "--mem-budget-mb", str(budget),
            "--tag", tag,
        ])
        summary_file = PHASE2_DIR / tag / "phase2_summary.json"
        consolidated["budget_sweep"][str(budget)] = json.loads(summary_file.read_text())["aggregated"]

    if not args.skip_ewma:
        for rate in args.ewma_rates:
            tag = f"ewma_r{str(rate).replace('.', '_')}_mem400"
            run_cmd([
                str(PYTHON_BIN), str(PROJECT_ROOT / "scripts/run_phase2_azure.py"),
                "--wasmtime-bin", args.wasmtime_bin,
                "--modes", "hybrid-ewma",
                "--seeds", *[str(s) for s in args.seeds],
                "--trace-prefix", "azure_sweep_15fn",
                "--max-wasm", "16",
                "--max-oci", "16",
                "--mem-budget-mb", "400",
                "--prewarm-rate", str(rate),
                "--tag", tag,
            ])
            summary_file = PHASE2_DIR / tag / "phase2_summary.json"
            consolidated["ewma_sweep_400mb"][str(rate)] = json.loads(summary_file.read_text())["aggregated"]["hybrid-ewma"]

    out_path = PHASE2_DIR / "budget_sweep_summary.json"
    out_path.write_text(json.dumps(consolidated, indent=2) + "\n")
    print(f"\n>>> Saved consolidated budget & EWMA sweep summary to: {out_path}")

    # Print compact summary table
    print("\n=== MEMORY BUDGET SWEEP SUMMARY (p95 ms / Cold Rate % / Mean Live Workers) ===")
    header = f"{'Policy':20s} | " + " | ".join(f"{b} MB".center(22) for b in args.budgets)
    print(header)
    print("-" * len(header))
    for m in SWEEP_MODES:
        cols = []
        for b in args.budgets:
            v = consolidated["budget_sweep"][str(b)][m]
            cols.append(f"{v['p95_ms']['mean']:6.0f}ms / {v['cold_rate_pct']['mean']:4.1f}% / {v['mean_live_workers']['mean']:3.1f}w")
        print(f"{m:20s} | " + " | ".join(f"{c:>22s}" for c in cols))

    if consolidated["ewma_sweep_400mb"]:
        print("\n=== EWMA PREWARM RATE SWEEP AT 400 MB ===")
        for r, v in consolidated["ewma_sweep_400mb"].items():
            print(f"  r_prewarm={r:4s} req/s | p50={v['p50_ms']['mean']:6.1f}±{v['p50_ms']['ci95']:4.1f} "
                  f"| p95={v['p95_ms']['mean']:6.1f}±{v['p95_ms']['ci95']:4.1f} "
                  f"| p99={v['p99_ms']['mean']:6.1f}±{v['p99_ms']['ci95']:5.1f} "
                  f"| cold={v['cold_rate_pct']['mean']:4.1f}% | wasm={v['wasm_share_pct']['mean']:4.1f}%")


if __name__ == "__main__":
    main()
