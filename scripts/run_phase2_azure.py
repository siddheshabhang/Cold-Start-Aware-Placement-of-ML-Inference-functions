#!/usr/bin/env python3
"""
scripts/run_phase2_azure.py
───────────────────────────
Automated Phase 2 benchmark runner (Points 4, 5, 6, 7) on native Linux:
  - 15 competing ML functions under tight memory pressure (--mem-budget-mb 250)
  - 5 placement modes:
      1. all-wasm
      2. all-container       (containerd + runc, scale-to-zero)
      3. keep-warm-container (containerd + runc, no idle timeout, LRU under budget)
      4. hybrid-no-ewma      (ablation: warm OCI -> warm WASM -> WASM + unconditional OCI prewarm)
      5. hybrid-ewma         (full proposed EWMA spike-aware policy)
  - Real Microsoft Azure Functions 2019 trace slices across 3 seeds (42, 101, 202)
  - REAL 1x3x224x224 float32 tensor payload (models/smoke_test_input.json)
  - Computes mean ± 95% CI across seeds and saves raw CSVs + summary JSON.

Usage (on Linux VM inside tmux):
    sudo .venv/bin/python scripts/run_phase2_azure.py \
      --wasmtime-bin /home/iiitb/.wasmtime/bin/wasmtime
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GATEWAY_BIN  = PROJECT_ROOT / "gateway/gateway"
WASM_BIN     = PROJECT_ROOT / "workers/wasm-worker/wasm-worker-simd128.cwasm"
OCI_BINARY      = PROJECT_ROOT / "oci-bundle/rootfs/usr/local/bin/oci-worker-mimalloc"
OCI_BINARY_MUSL = PROJECT_ROOT / "oci-bundle/rootfs/usr/local/bin/oci-worker-musl"
MODELS_DIR      = PROJECT_ROOT / "models"
TENSOR_FILE     = MODELS_DIR / "smoke_test_input.json"
TRACES_DIR      = PROJECT_ROOT / "benchmark/traces"
RESULTS_DIR     = PROJECT_ROOT / "benchmark/results/phase2"

MODES = [
    "all-wasm",
    "all-container",
    "all-container-musl",
    "keep-warm-container",
    "hybrid-no-ewma",
    "hybrid-ewma",
]


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(p / 100.0 * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def mean_ci95(vals: list[float]) -> tuple[float, float]:
    """Compute sample mean and 95% Student-t confidence half-width (df = n - 1)."""
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = statistics.fmean(vals)
    if n == 1:
        return m, 0.0
    s = statistics.stdev(vals)
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    return m, t_crit * s / math.sqrt(n)


def collect_versions(wasmtime_bin: str) -> dict[str, str]:
    versions = {}
    for name, cmd in [
        ("wasmtime", [wasmtime_bin, "--version"]),
        ("crun", ["crun", "--version"]),
        ("runc", ["runc", "--version"]),
        ("containerd", ["containerd", "--version"]),
    ]:
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=5)
            versions[name] = out.splitlines()[0].strip()
        except Exception:
            versions[name] = "unknown"
    return versions


def wait_for_gateway(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Gateway did not become healthy at {url} within {timeout_s}s")


def cleanup_orphan_ctr() -> None:
    """Ensure zero leftover ml-oci-* containerd tasks between runs."""
    res = subprocess.run(["ctr", "tasks", "ls"], capture_output=True, text=True)
    if res.returncode == 0:
        for line in res.stdout.splitlines()[1:]:
            parts = line.split()
            if parts and parts[0].startswith("ml-oci-"):
                cid = parts[0]
                subprocess.run(["ctr", "tasks", "kill", "-s", "SIGKILL", cid], capture_output=True)
                subprocess.run(["ctr", "tasks", "delete", "-f", cid], capture_output=True)
                subprocess.run(["ctr", "containers", "rm", cid], capture_output=True)


async def send_one_request(
    host: str,
    port: int,
    fn_id: str,
    phase: str,
    payload_bytes: bytes,
    sem: asyncio.Semaphore,
    timeout_s: float = 65.0,
) -> dict:
    async with sem:
        t0 = time.perf_counter()
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=10.0)
            path = f"/infer?fn={fn_id}"
            req = (
                f"POST {path} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload_bytes)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + payload_bytes
            writer.write(req)
            await writer.drain()

            raw = await asyncio.wait_for(reader.read(), timeout=timeout_s)
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

            wall_ms = (time.perf_counter() - t0) * 1000.0
            header_end = raw.find(b"\r\n\r\n")
            if header_end < 0:
                return {"ok": False, "phase": phase, "fn_id": fn_id, "wall_ms": wall_ms, "error": "malformed HTTP"}
            status_line = raw[: raw.find(b"\r\n")].decode("ascii", errors="replace")
            body = raw[header_end + 4 :]
            if "200" not in status_line:
                return {"ok": False, "phase": phase, "fn_id": fn_id, "wall_ms": wall_ms, "error": status_line}
            resp = json.loads(body.decode("utf-8"))
            return {
                "ok": True,
                "phase": phase,
                "fn_id": fn_id,
                "wall_ms": wall_ms,
                "total_latency_ms": float(resp.get("total_latency_ms", wall_ms)),
                "inference_ms": float(resp.get("inference_ms", 0.0)),
                "runtime_used": resp.get("runtime_used", ""),
                "is_cold_start": bool(resp.get("is_cold_start", False)),
                "worker_rss_mb": float(resp.get("worker_rss_mb", 0.0)),
                "live_workers": int(resp.get("live_workers", 0)),
                "busy_workers": int(resp.get("busy_workers", 0)),
                "total_pool_rss_mb": float(resp.get("total_pool_rss_mb", 0.0)),
            }
        except Exception as exc:
            return {
                "ok": False,
                "phase": phase,
                "fn_id": fn_id,
                "wall_ms": (time.perf_counter() - t0) * 1000.0,
                "error": str(exc),
            }


async def replay_trace(trace_csv: Path, port: int, payload_bytes: bytes, max_in_flight: int = 16) -> tuple[list[dict], float]:
    events: list[tuple[float, str, str]] = []
    with trace_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            events.append((float(row["offset_sec"]), row["function_id"], row["phase"]))

    sem = asyncio.Semaphore(max_in_flight)
    t_start = time.perf_counter()
    tasks = []

    async def scheduled_call(offset: float, fn_id: str, phase: str) -> dict:
        delay = (t_start + offset) - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        return await send_one_request("127.0.0.1", port, fn_id, phase, payload_bytes, sem)

    for offset, fn_id, phase in events:
        tasks.append(asyncio.create_task(scheduled_call(offset, fn_id, phase)))

    results = await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - t_start
    return list(results), elapsed


def run_single_trial(
    mode: str,
    seed: int,
    trace_csv: Path,
    payload_bytes: bytes,
    args: argparse.Namespace,
) -> dict:
    csv_out = RESULTS_DIR / f"{mode}_seed{seed}.csv"
    log_out = RESULTS_DIR / f"{mode}_seed{seed}_gateway.log"
    cleanup_orphan_ctr()

    gw_mode = "all-container" if mode == "all-container-musl" else mode
    oci_bin_path = OCI_BINARY_MUSL if mode == "all-container-musl" else OCI_BINARY
    if not oci_bin_path.exists():
        oci_bin_path = PROJECT_ROOT / "oci-bundle/rootfs/usr/local/bin/oci-worker"
    mem_press = args.mem_pressure_mb if args.mem_pressure_mb > 0 else round(args.mem_budget_mb * 0.85, 1)

    gw_cmd = [
        str(GATEWAY_BIN),
        f"--port={args.port}",
        f"--mode={gw_mode}",
        f"--oci-runtime={args.oci_runtime}",
        f"--oci-binary={oci_bin_path}",
        f"--wasmtime-bin={args.wasmtime_bin}",
        f"--wasm-bin={WASM_BIN}",
        f"--models-dir={MODELS_DIR}",
        f"--idle-timeout={args.idle_timeout}",
        f"--max-wasm={args.max_wasm}",
        f"--max-oci={args.max_oci}",
        f"--mem-budget-mb={args.mem_budget_mb}",
        f"--mem-pressure-mb={mem_press}",
        f"--prewarm-rate={args.prewarm_rate}",
        f"--csv-out={csv_out}",
    ]

    with log_out.open("w") as lf:
        gw_proc = subprocess.Popen(gw_cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            wait_for_gateway(f"http://127.0.0.1:{args.port}", timeout_s=20.0)
            records, elapsed = asyncio.run(replay_trace(trace_csv, args.port, payload_bytes))
        finally:
            gw_proc.send_signal(signal.SIGTERM)
            try:
                gw_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                gw_proc.kill()
                gw_proc.wait()
            cleanup_orphan_ctr()

    ok_recs = [r for r in records if r["ok"]]
    err_cnt = len(records) - len(ok_recs)
    lat = sorted(r["total_latency_ms"] for r in ok_recs)
    cold_lat = sorted(r["total_latency_ms"] for r in ok_recs if r["is_cold_start"])
    burst_lat = sorted(r["total_latency_ms"] for r in ok_recs if r["phase"] == "bursty")
    steady_lat = sorted(r["total_latency_ms"] for r in ok_recs if r["phase"] == "steady")
    rss_vals = [r["worker_rss_mb"] for r in ok_recs if r["worker_rss_mb"] > 0]
    live_vals = [r["live_workers"] for r in ok_recs if r.get("live_workers", 0) > 0]
    pool_rss_vals = [r["total_pool_rss_mb"] for r in ok_recs if r.get("total_pool_rss_mb", 0) > 0]
    wasm_share = sum(1 for r in ok_recs if r["runtime_used"] == "wasm") / max(1, len(ok_recs)) * 100.0

    summary = {
        "mode": mode,
        "seed": seed,
        "total_requests": len(records),
        "ok_requests": len(ok_recs),
        "errors": err_cnt,
        "elapsed_sec": round(elapsed, 2),
        "throughput_rps": round(len(ok_recs) / max(0.1, elapsed), 3),
        "p50_ms": round(percentile(lat, 50), 2),
        "p95_ms": round(percentile(lat, 95), 2),
        "p99_ms": round(percentile(lat, 99), 2),
        "cold_count": len(cold_lat),
        "cold_rate_pct": round(len(cold_lat) / max(1, len(ok_recs)) * 100.0, 2),
        "cold_p50_ms": round(percentile(cold_lat, 50), 2),
        "cold_p99_ms": round(percentile(cold_lat, 99), 2),
        "burst_p99_ms": round(percentile(burst_lat, 99), 2),
        "steady_p50_ms": round(percentile(steady_lat, 50), 2),
        "mean_rss_mb": round(statistics.fmean(rss_vals), 2) if rss_vals else 0.0,
        "peak_rss_mb": round(max(rss_vals), 2) if rss_vals else 0.0,
        "mean_live_workers": round(statistics.fmean(live_vals), 2) if live_vals else 0.0,
        "max_live_workers": int(max(live_vals)) if live_vals else 0,
        "mean_pool_rss_mb": round(statistics.fmean(pool_rss_vals), 2) if pool_rss_vals else 0.0,
        "peak_pool_rss_mb": round(max(pool_rss_vals), 2) if pool_rss_vals else 0.0,
        "wasm_share_pct": round(wasm_share, 1),
    }
    print(
        f"  [{mode:19s} | seed={seed}] ok={summary['ok_requests']}/{summary['total_requests']} "
        f"| p50={summary['p50_ms']:6.1f} p95={summary['p95_ms']:6.1f} p99={summary['p99_ms']:6.1f}ms "
        f"| cold={summary['cold_rate_pct']:4.1f}% | live={summary['mean_live_workers']:3.1f}(max {summary['max_live_workers']}) "
        f"| pool_rss={summary['mean_pool_rss_mb']:5.1f}(pk {summary['peak_pool_rss_mb']:5.1f})MB"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 multi-function Azure trace 5-mode benchmark")
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404, 505, 606, 707, 808, 909])
    parser.add_argument("--num-fns", type=int, default=15)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--oci-runtime", default="containerd", choices=["containerd", "crun", "runc"])
    parser.add_argument("--wasmtime-bin", default=str(Path.home() / ".wasmtime/bin/wasmtime"))
    parser.add_argument("--idle-timeout", default="15s")
    parser.add_argument("--max-wasm", type=int, default=16)
    parser.add_argument("--max-oci", type=int, default=16)
    parser.add_argument("--mem-budget-mb", type=float, default=250.0)
    parser.add_argument("--mem-pressure-mb", type=float, default=0.0, help="0 = auto (85% of mem-budget-mb)")
    parser.add_argument("--prewarm-rate", type=float, default=1.5)
    parser.add_argument("--trace-prefix", default="azure_real_15fn", help="Trace filename prefix before _seed<N>.csv")
    parser.add_argument("--tag", default="", help="Optional output suffix (e.g. mem150, mem400)")
    args = parser.parse_args()

    if not GATEWAY_BIN.exists():
        print(f"ERROR: Gateway binary missing at {GATEWAY_BIN}. Rebuild with `cd gateway && go build -o gateway .`", file=sys.stderr)
        sys.exit(1)
    if not TENSOR_FILE.exists():
        print(f"ERROR: Real tensor payload missing at {TENSOR_FILE}.", file=sys.stderr)
        sys.exit(1)

    versions = collect_versions(args.wasmtime_bin)
    print("=== SOFTWARE VERSIONS ===")
    for k, v in versions.items():
        print(f"  {k:12s}: {v}")

    global RESULTS_DIR
    payload_bytes = json.dumps(json.loads(TENSOR_FILE.read_text()), separators=(",", ":")).encode("utf-8")
    out_dir = RESULTS_DIR / args.tag if args.tag else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR = out_dir

    all_trials: list[dict] = []
    print(f"\n=== PHASE 2 MULTI-FUNCTION AZURE BENCHMARK ({args.num_fns} fns, {len(args.seeds)} seeds, mem_budget={args.mem_budget_mb}MB, max_wasm={args.max_wasm}, max_oci={args.max_oci}, prewarm_rate={args.prewarm_rate}, oci={args.oci_runtime}) ===")
    for mode in args.modes:
        for seed in args.seeds:
            trace_csv = TRACES_DIR / f"{args.trace_prefix}_seed{seed}.csv"
            if not trace_csv.exists():
                print(f"ERROR: Missing trace {trace_csv}. Run scripts/fetch_azure_traces.py first.", file=sys.stderr)
                sys.exit(1)
            trial = run_single_trial(mode, seed, trace_csv, payload_bytes, args)
            all_trials.append(trial)
            time.sleep(2.0)

    # Aggregate across seeds per mode with exact Student-t 95% CI
    n_seeds = len(args.seeds)
    ci_method = f"Student-t (df={n_seeds - 1}, alpha=0.05)"
    aggregated: dict[str, dict] = {}
    print(f"\n=== PHASE 2 AGGREGATED RESULTS (MEAN ± 95% {ci_method}) ===")
    print(f"{'Mode':20s} | {'p50 (ms)':>14s} | {'p95 (ms)':>14s} | {'p99 (ms)':>14s} | {'Cold %':>11s} | {'Live Wk':>10s} | {'Pool RSS':>12s}")
    print("-" * 116)
    for mode in args.modes:
        mt = [t for t in all_trials if t["mode"] == mode]
        metrics = {}
        for key in [
            "p50_ms", "p95_ms", "p99_ms", "cold_rate_pct", "cold_p50_ms", "cold_p99_ms",
            "burst_p99_ms", "throughput_rps", "mean_rss_mb", "peak_rss_mb",
            "mean_live_workers", "max_live_workers", "mean_pool_rss_mb", "peak_pool_rss_mb",
            "wasm_share_pct",
        ]:
            m, ci = mean_ci95([float(t[key]) for t in mt])
            metrics[key] = {"mean": round(m, 2), "ci95": round(ci, 2)}
        metrics["n_seeds"] = len(mt)
        metrics["ci_method"] = ci_method
        metrics["total_ok_requests"] = sum(t["ok_requests"] for t in mt)
        metrics["per_seed_p50_ms"] = [t["p50_ms"] for t in mt]
        metrics["per_seed_p95_ms"] = [t["p95_ms"] for t in mt]
        metrics["per_seed_p99_ms"] = [t["p99_ms"] for t in mt]
        aggregated[mode] = metrics
        print(
            f"{mode:20s} | {metrics['p50_ms']['mean']:6.1f}±{metrics['p50_ms']['ci95']:5.1f} "
            f"| {metrics['p95_ms']['mean']:6.1f}±{metrics['p95_ms']['ci95']:5.1f} "
            f"| {metrics['p99_ms']['mean']:6.1f}±{metrics['p99_ms']['ci95']:5.1f} "
            f"| {metrics['cold_rate_pct']['mean']:4.1f}±{metrics['cold_rate_pct']['ci95']:4.1f}% "
            f"| {metrics['mean_live_workers']['mean']:4.1f}(pk {metrics['max_live_workers']['mean']:3.0f}) "
            f"| {metrics['mean_pool_rss_mb']['mean']:5.1f}±{metrics['mean_pool_rss_mb']['ci95']:4.1f}"
        )

    out_path = RESULTS_DIR / "phase2_summary.json"
    out_path.write_text(json.dumps({
        "versions": versions,
        "ci_method": ci_method,
        "config": vars(args),
        "trials": all_trials,
        "aggregated": aggregated,
    }, indent=2) + "\n")
    print(f"\nSaved Phase 2 summary to: {out_path}")


if __name__ == "__main__":
    main()
