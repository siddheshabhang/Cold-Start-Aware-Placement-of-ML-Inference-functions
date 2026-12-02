#!/usr/bin/env python3
"""
scripts/benchmark_gate1.py
──────────────────────────
Gate 1 validity microbenchmarks (Dr. Thangaraju's Points 1, 2, and 3) on native Linux:
  1. Cold-start latency breakdown (runtime init vs. ONNX model load) with n >= 30:
       - Wasmtime uncompiled (.wasm, no SIMD)
       - Wasmtime precompiled (.cwasm, no SIMD)
       - Wasmtime precompiled (.cwasm, +simd128)
       - Native OCI container via crun (lower-level OCI baseline)
       - Native OCI container via runc (reference OCI baseline)
  2. Identical Linux kernel memory accounting (/proc/<pid>/smaps_rollup RSS & PSS)
     for both Wasmtime and crun/runc workers.
  3. Warm inference latency on the REAL tensor payload (models/smoke_test_input.json):
       - WASM (no SIMD) vs. WASM (+simd128) vs. Native OCI (crun)

Usage (on Linux VM):
    sudo .venv/bin/python scripts/benchmark_gate1.py --cold-n 30 --warm-n 50
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WASM_DIR     = PROJECT_ROOT / "workers/wasm-worker"
BUNDLE_SERVE = PROJECT_ROOT / "oci-bundle/serve"
MODELS_DIR   = PROJECT_ROOT / "models"
TENSOR_FILE  = MODELS_DIR / "smoke_test_input.json"
OUT_JSON     = PROJECT_ROOT / "benchmark/results/gate1_results.json"


def read_proc_mem_mb(pid: int) -> tuple[float, float]:
    """Read (RSS_MB, PSS_MB) from Linux /proc/<pid>/smaps_rollup."""
    smaps = Path(f"/proc/{pid}/smaps_rollup")
    rss_kb = pss_kb = 0.0
    if smaps.exists():
        for line in smaps.read_text().splitlines():
            if line.startswith("Rss:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("Pss:"):
                pss_kb = float(line.split()[1])
    return rss_kb / 1024.0, pss_kb / 1024.0


def query_oci_pid(runtime: str, cid: str) -> int:
    res = subprocess.run([runtime, "state", cid], capture_output=True, text=True, timeout=5)
    if res.returncode == 0 and res.stdout.strip():
        return int(json.loads(res.stdout).get("pid", 0))
    return 0


def summarize(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"n": 0}
    s = sorted(values)
    mean = statistics.fmean(s)
    std = statistics.stdev(s) if n > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(p / 100.0 * n)) - 1))
        return s[idx]
    return {
        "n": n,
        "mean": round(mean, 2),
        "std": round(std, 2),
        "ci95": round(ci95, 2),
        "p50": round(pct(50), 2),
        "p95": round(pct(95), 2),
        "p99": round(pct(99), 2),
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
    }


def spawn_and_measure_cold(kind: str, cmd: list[str], oci_runtime: str | None = None, cid: str | None = None) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline()
        total_ms = (time.perf_counter() - t0) * 1000.0
        if not line:
            err = proc.stderr.read()
            raise RuntimeError(f"{kind} exited before ready: {err}")
        banner = json.loads(line.strip())
        if banner.get("status") != "ready":
            raise RuntimeError(f"{kind} unexpected banner: {line}")
        load_ms = float(banner.get("load_ms", 0.0))

        # Measure identical Linux /proc/<pid>/smaps_rollup RSS & PSS while warm
        target_pid = proc.pid
        if oci_runtime and cid:
            oci_pid = query_oci_pid(oci_runtime, cid)
            if oci_pid > 0:
                target_pid = oci_pid
        rss_mb, pss_mb = read_proc_mem_mb(target_pid)

        return {
            "total_cold_ms": total_ms,
            "model_load_ms": load_ms,
            "runtime_init_ms": max(0.0, total_ms - load_ms),
            "rss_mb": rss_mb,
            "pss_mb": pss_mb,
        }
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait()
        if oci_runtime and cid:
            subprocess.run([oci_runtime, "delete", "-f", cid], capture_output=True)


def measure_warm_inference(kind: str, cmd: list[str], payload: str, warm_n: int,
                           oci_runtime: str | None = None, cid: str | None = None) -> dict:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        banner_line = proc.stdout.readline()
        if not banner_line:
            raise RuntimeError(f"{kind} failed to start: {proc.stderr.read()}")

        # 3 warmup iterations (excluded from stats)
        for _ in range(3):
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
            _ = proc.stdout.readline()

        e2e_latencies = []
        infer_latencies = []
        last_resp = {}
        for _ in range(warm_n):
            t0 = time.perf_counter()
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
            resp_line = proc.stdout.readline()
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            resp = json.loads(resp_line.strip())
            e2e_latencies.append(e2e_ms)
            infer_latencies.append(float(resp["inference_ms"]))
            last_resp = resp

        target_pid = proc.pid
        if oci_runtime and cid:
            oci_pid = query_oci_pid(oci_runtime, cid)
            if oci_pid > 0:
                target_pid = oci_pid
        rss_mb, pss_mb = read_proc_mem_mb(target_pid)

        return {
            "e2e_ms": summarize(e2e_latencies),
            "inference_ms": summarize(infer_latencies),
            "rss_mb": round(rss_mb, 2),
            "pss_mb": round(pss_mb, 2),
            "sample_output": {
                "class_id": last_resp.get("class_id"),
                "label": last_resp.get("label"),
                "confidence": last_resp.get("confidence"),
            },
        }
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait()
        if oci_runtime and cid:
            subprocess.run([oci_runtime, "delete", "-f", cid], capture_output=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1 native Linux validity benchmarks")
    parser.add_argument("--cold-n", type=int, default=30, help="Cold-start trials per runtime (default: 30)")
    parser.add_argument("--warm-n", type=int, default=50, help="Warm inference trials per runtime (default: 50)")
    parser.add_argument("--wasmtime-bin", default="wasmtime")
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    if not TENSOR_FILE.exists():
        print(f"ERROR: Real tensor payload missing at {TENSOR_FILE}. Run scripts/download_model.py first.", file=sys.stderr)
        sys.exit(1)

    payload = json.dumps(json.loads(TENSOR_FILE.read_text()), separators=(",", ":"))

    wasm_nosimd_jit = WASM_DIR / "wasm-worker-nosimd.wasm"
    wasm_nosimd_aot = WASM_DIR / "wasm-worker-nosimd.cwasm"
    wasm_simd_aot   = WASM_DIR / "wasm-worker-simd128.cwasm"

    configs = [
        ("wasm_nosimd_jit",  [args.wasmtime_bin, "run", "--dir", f"{MODELS_DIR}::/models", "--", str(wasm_nosimd_jit), "--serve"], None),
        ("wasm_nosimd_aot",  [args.wasmtime_bin, "run", "--allow-precompiled", "--dir", f"{MODELS_DIR}::/models", "--", str(wasm_nosimd_aot), "--serve"], None),
        ("wasm_simd128_aot", [args.wasmtime_bin, "run", "--allow-precompiled", "--dir", f"{MODELS_DIR}::/models", "--", str(wasm_simd_aot), "--serve"], None),
        ("oci_crun",         ["crun", "run", "--bundle", str(BUNDLE_SERVE)], "crun"),
        ("oci_runc",         ["runc", "run", "--bundle", str(BUNDLE_SERVE)], "runc"),
    ]

    results: dict = {
        "system": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpus": os.cpu_count(),
            "cold_n": args.cold_n,
            "warm_n": args.warm_n,
        },
        "cold_start": {},
        "warm_inference": {},
    }

    print(f"=== GATE 1 COLD-START BENCHMARK (n={args.cold_n} per runtime) ===")
    for name, base_cmd, oci_rt in configs:
        trials = []
        for i in range(args.cold_n):
            cid = f"gate1-{name}-{os.getpid()}-{i}" if oci_rt else None
            cmd = base_cmd + ([cid] if cid else [])
            trials.append(spawn_and_measure_cold(name, cmd, oci_rt, cid))

        summary = {
            "total_cold_ms": summarize([t["total_cold_ms"] for t in trials]),
            "runtime_init_ms": summarize([t["runtime_init_ms"] for t in trials]),
            "model_load_ms": summarize([t["model_load_ms"] for t in trials]),
            "rss_mb": summarize([t["rss_mb"] for t in trials]),
            "pss_mb": summarize([t["pss_mb"] for t in trials]),
        }
        results["cold_start"][name] = summary
        tc = summary["total_cold_ms"]
        ri = summary["runtime_init_ms"]
        ml = summary["model_load_ms"]
        rs = summary["rss_mb"]
        ps = summary["pss_mb"]
        print(f"  {name:18s} | cold={tc['mean']:6.1f}±{tc['ci95']:4.1f}ms (p50={tc['p50']:6.1f}, p99={tc['p99']:6.1f}) "
              f"[init={ri['mean']:5.1f} + load={ml['mean']:5.1f}] | RSS={rs['mean']:5.1f}MB PSS={ps['mean']:5.1f}MB")

    print(f"\n=== GATE 1 WARM INFERENCE BENCHMARK (n={args.warm_n}, REAL TENSOR PAYLOAD) ===")
    warm_configs = [
        ("wasm_nosimd",  [args.wasmtime_bin, "run", "--allow-precompiled", "--dir", f"{MODELS_DIR}::/models", "--", str(wasm_nosimd_aot), "--serve"], None),
        ("wasm_simd128", [args.wasmtime_bin, "run", "--allow-precompiled", "--dir", f"{MODELS_DIR}::/models", "--", str(wasm_simd_aot), "--serve"], None),
        ("oci_crun",     ["crun", "run", "--bundle", str(BUNDLE_SERVE)], "crun"),
    ]
    for name, base_cmd, oci_rt in warm_configs:
        cid = f"gate1-warm-{name}-{os.getpid()}" if oci_rt else None
        cmd = base_cmd + ([cid] if cid else [])
        wres = measure_warm_inference(name, cmd, payload, args.warm_n, oci_rt, cid)
        results["warm_inference"][name] = wres
        im = wres["inference_ms"]
        em = wres["e2e_ms"]
        out = wres["sample_output"]
        print(f"  {name:18s} | infer={im['mean']:6.1f}±{im['ci95']:4.1f}ms (p50={im['p50']:6.1f}, p99={im['p99']:6.1f}) "
              f"| e2e={em['mean']:6.1f}ms | RSS={wres['rss_mb']:5.1f}MB | class={out['class_id']} ({out['confidence']:.4f})")

    # Highlight the two key Gate 1 ratios
    crun_cold = results["cold_start"]["oci_crun"]["total_cold_ms"]["mean"]
    wasm_aot_cold = results["cold_start"]["wasm_simd128_aot"]["total_cold_ms"]["mean"]
    crun_warm = results["warm_inference"]["oci_crun"]["inference_ms"]["mean"]
    wasm_nosimd_warm = results["warm_inference"]["wasm_nosimd"]["inference_ms"]["mean"]
    wasm_simd_warm = results["warm_inference"]["wasm_simd128"]["inference_ms"]["mean"]

    print("\n=== GATE 1 HEADLINE RATIOS (NATIVE LINUX) ===")
    print(f"  Cold-start ratio (crun / WASM AOT)       : {crun_cold / wasm_aot_cold:.2f}x  ({crun_cold:.1f} ms vs {wasm_aot_cold:.1f} ms)")
    print(f"  Warm gap WITHOUT SIMD (WASM / OCI crun)  : {wasm_nosimd_warm / crun_warm:.2f}x  ({wasm_nosimd_warm:.1f} ms vs {crun_warm:.1f} ms)")
    print(f"  Warm gap WITH +simd128 (WASM / OCI crun) : {wasm_simd_warm / crun_warm:.2f}x  ({wasm_simd_warm:.1f} ms vs {crun_warm:.1f} ms)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved full JSON results to: {args.out}")


if __name__ == "__main__":
    main()
