#!/usr/bin/env python3
"""
benchmark/run_experiment.py
───────────────────────────
One-command reproducible experiment runner for all 3 placement modes:
  1. all-wasm
  2. all-container
  3. hybrid

For each mode, this script:
  - Launches `./gateway/gateway` with clean per-mode CSV output
  - Waits for `GET /health` readiness
  - Replays the EXACT SAME deterministic bursty trace via `load_generator.py`
  - Gracefully stops the gateway (SIGTERM) so all workers/containers are
    cleaned up and RAM returns to baseline before the next mode starts
  - Merges all 3 CSVs into `benchmark/results/all_modes.csv`
  - Prints a publication-ready summary table
  - Runs `plot_results.py` if matplotlib/numpy/pandas are installed

Usage:
    # Full 5-minute-per-mode paper benchmark (~15 min total):
    python3 benchmark/run_experiment.py --duration-min 5

    # Fast 2-minute-per-mode smoke benchmark (~6 min total):
    python3 benchmark/run_experiment.py --duration-min 2

    # Run only specific modes:
    python3 benchmark/run_experiment.py --duration-min 2 --modes hybrid all-wasm
"""

import argparse
import csv
import json
import math
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GATEWAY_BIN = PROJECT_ROOT / "gateway/gateway"
MODELS_DIR = PROJECT_ROOT / "models"
WASM_BIN = PROJECT_ROOT / "workers/wasm-worker/target/wasm32-wasip1/release/wasm-worker.wasm"
TRACES_DIR = PROJECT_ROOT / "benchmark/traces"
RESULTS_DIR = PROJECT_ROOT / "benchmark/results"
PLOTS_DIR = PROJECT_ROOT / "benchmark/plots"


def wait_for_health(url: str, timeout_sec: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Gateway at {url} did not become healthy within {timeout_sec}s")


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def merge_csvs(mode_csvs: list[Path], out_path: Path) -> None:
    header = None
    all_rows = []
    for p in mode_csvs:
        if not p.exists():
            continue
        with open(p, newline="") as f:
            r = list(csv.reader(f))
            if not r:
                continue
            if header is None:
                header = r[0]
            all_rows.extend(r[1:])

    if header:
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(all_rows)


def summarize_csv(path: Path) -> dict:
    total_lats, infer_lats, cold_lats, rss_vals = [], [], [], []
    wasm_n, oci_n = 0, 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            tl = float(row["total_latency_ms"])
            il = float(row["inference_latency_ms"])
            rss = float(row["worker_rss_mb"])
            is_cold = row["is_cold_start"].lower() == "true"
            total_lats.append(tl)
            infer_lats.append(il)
            rss_vals.append(rss)
            if is_cold:
                cold_lats.append(tl)
            if row["runtime_used"] == "wasm":
                wasm_n += 1
            else:
                oci_n += 1
    return {
        "n": len(total_lats),
        "p50_ms": percentile(total_lats, 50),
        "p95_ms": percentile(total_lats, 95),
        "p99_ms": percentile(total_lats, 99),
        "cold_n": len(cold_lats),
        "cold_p50_ms": percentile(cold_lats, 50),
        "cold_p99_ms": percentile(cold_lats, 99),
        "mean_rss_mb": sum(rss_vals) / len(rss_vals) if rss_vals else 0.0,
        "wasm_n": wasm_n,
        "oci_n": oci_n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 3-mode benchmark suite")
    parser.add_argument("--duration-min", type=int, default=5, help="Trace length in minutes per mode (default: 5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--idle-timeout", default="15s", help="Gateway scale-to-zero idle timeout")
    parser.add_argument("--idle-gap-sec", type=float, default=19.0, help="Quiet lull duration in trace (> idle-timeout)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--max-wasm", type=int, default=6)
    parser.add_argument("--max-oci", type=int, default=2)
    parser.add_argument("--payload-mode", choices=["mock", "tensor"], default="mock")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["all-wasm", "all-container", "hybrid"],
        choices=["all-wasm", "all-container", "hybrid"],
    )
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    if not GATEWAY_BIN.exists():
        print(f"⚙  Building Go gateway at {GATEWAY_BIN} ...")
        subprocess.run(["go", "build", "-o", "gateway", "."], cwd=PROJECT_ROOT / "gateway", check=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate deterministic paired trace
    prefix = f"azure_bursty_{args.duration_min}min"
    events_csv = TRACES_DIR / f"{prefix}_events.csv"
    phases_json = TRACES_DIR / f"{prefix}_phases.json"

    print("═══════════════════════════════════════════════════════════════")
    print(f"  Step 1: Generating {args.duration_min}-min bursty Azure-format trace")
    print("═══════════════════════════════════════════════════════════════")
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "benchmark/generate_trace.py"),
            "--duration-min", str(args.duration_min),
            "--seed", str(args.seed),
            "--idle-gap-sec", str(args.idle_gap_sec),
            "--out-prefix", prefix,
        ],
        check=True,
    )

    url = f"http://127.0.0.1:{args.port}"
    mode_csvs: list[Path] = []

    # 2. Run each mode cleanly with full teardown between runs
    for mode in args.modes:
        csv_path = RESULTS_DIR / f"{mode}.csv"
        summary_path = RESULTS_DIR / f"{mode}_summary.json"
        log_path = RESULTS_DIR / f"{mode}_gateway.log"
        if csv_path.exists():
            csv_path.unlink()

        print("\n═══════════════════════════════════════════════════════════════")
        print(f"  Running Mode: {mode}  (output -> {csv_path.name})")
        print("═══════════════════════════════════════════════════════════════")

        gw_cmd = [
            str(GATEWAY_BIN),
            f"--port={args.port}",
            f"--mode={mode}",
            f"--idle-timeout={args.idle_timeout}",
            f"--max-wasm={args.max_wasm}",
            f"--max-oci={args.max_oci}",
            f"--wasm-bin={WASM_BIN}",
            f"--models-dir={MODELS_DIR}",
            f"--csv-out={csv_path}",
        ]

        with open(log_path, "w") as log_file:
            gw_proc = subprocess.Popen(gw_cmd, stdout=log_file, stderr=subprocess.STDOUT)
            try:
                wait_for_health(url)
                print(f"✅ Gateway healthy (pid={gw_proc.pid}, log={log_path.name})")

                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "benchmark/load_generator.py"),
                        "--trace", str(events_csv),
                        "--url", url,
                        "--payload-mode", args.payload_mode,
                        "--summary-out", str(summary_path),
                    ],
                    check=True,
                )
            finally:
                print(f"⏹  Stopping gateway ({mode}) and reclaiming all worker RAM ...")
                gw_proc.send_signal(signal.SIGTERM)
                try:
                    gw_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    gw_proc.kill()
                    gw_proc.wait()
                time.sleep(3.0)

        mode_csvs.append(csv_path)

    # 3. Merge CSVs and print summary table
    merged_csv = RESULTS_DIR / "all_modes.csv"
    merge_csvs(mode_csvs, merged_csv)

    print("\n═══════════════════════════════════════════════════════════════")
    print("  EXPERIMENT SUMMARY (from Gateway CSV Logs)")
    print("═══════════════════════════════════════════════════════════════")
    print(f"{'Mode':<15} {'N':>5} {'p50(ms)':>8} {'p95(ms)':>8} {'p99(ms)':>8} {'ColdN':>6} {'ColdP50':>8} {'ColdP99':>8} {'RSS(MB)':>8} {'WASM/OCI':>10}")
    print("-" * 92)
    for mode in args.modes:
        p = RESULTS_DIR / f"{mode}.csv"
        if p.exists():
            s = summarize_csv(p)
            print(
                f"{mode:<15} {s['n']:>5} {s['p50_ms']:>8.1f} {s['p95_ms']:>8.1f} {s['p99_ms']:>8.1f} "
                f"{s['cold_n']:>6} {s['cold_p50_ms']:>8.1f} {s['cold_p99_ms']:>8.1f} "
                f"{s['mean_rss_mb']:>8.1f} {s['wasm_n']:>4}/{s['oci_n']:<5}"
            )
    print(f"\n✅ Combined CSV written to: {merged_csv}")

    # 4. Generate plots automatically if matplotlib is available
    if not args.skip_plots:
        try:
            import matplotlib  # noqa: F401
            import pandas  # noqa: F401
            print("\n📊 Generating 4 publication-ready IEEE plots ...")
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "benchmark/plot_results.py"),
                    "--results-dir", str(RESULTS_DIR),
                    "--phases-json", str(phases_json),
                    "--out-dir", str(PLOTS_DIR),
                ],
                check=True,
            )
        except ImportError:
            print(
                "\nℹ️  Skipping auto-plot (matplotlib/pandas not installed in this Python).\n"
                "   Install once and plot with:\n"
                "     pip3 install matplotlib numpy pandas\n"
                f"     python3 benchmark/plot_results.py --phases-json {phases_json}"
            )


if __name__ == "__main__":
    main()
