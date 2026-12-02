#!/usr/bin/env python3
"""
scripts/benchmark_wasinn.py
───────────────────────────
Gate 1 Point 3 completion:
  1. Checks native ONNX Runtime (C++ libonnxruntime) cold load, warm inference,
     and RSS/PSS on the exact same MobileNetV2 ONNX model & real tensor payload.
     (This gives the upper-bound ceiling of what a WASI-NN ONNX backend can achieve,
     plus its real host memory footprint.)
  2. Attempts to build & run `workers/wasinn-worker` under Wasmtime (`-S nn`) to
     measure actual WASI-NN cold start, warm inference, and RSS/PSS if the
     installed Wasmtime CLI has an ONNX/Tract WASI-NN backend compiled in.

Usage (on Linux VM):
    .venv/bin/python scripts/benchmark_wasinn.py --warm-n 50 --cold-n 10
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
MODEL_FILE   = MODELS_DIR / "mobilenetv2-int8.onnx"
TENSOR_FILE  = MODELS_DIR / "smoke_test_input.json"
WASINN_DIR   = PROJECT_ROOT / "workers/wasinn-worker"
OUT_JSON     = PROJECT_ROOT / "benchmark/results/gate1_wasinn.json"


def read_proc_mem_mb(pid: int) -> tuple[float, float]:
    smaps = Path(f"/proc/{pid}/smaps_rollup")
    rss_kb = pss_kb = 0.0
    if smaps.exists():
        for line in smaps.read_text().splitlines():
            if line.startswith("Rss:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("Pss:"):
                pss_kb = float(line.split()[1])
    return rss_kb / 1024.0, pss_kb / 1024.0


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
    }


def benchmark_native_ort(warm_n: int, intra_threads: int) -> dict:
    """Measure native C++ ONNX Runtime (single-threaded or multi-threaded)."""
    import onnxruntime as ort

    raw_json = json.loads(TENSOR_FILE.read_text())
    raw_bytes = base64.b64decode(raw_json["pixels"])
    tensor = np.frombuffer(raw_bytes, dtype=np.float32).reshape(1, 3, 224, 224)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1

    t_load = time.perf_counter()
    sess = ort.InferenceSession(str(MODEL_FILE), sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t_load) * 1000.0
    in_name = sess.get_inputs()[0].name

    for _ in range(3):
        _ = sess.run(None, {in_name: tensor})

    latencies = []
    out_arr = None
    for _ in range(warm_n):
        t0 = time.perf_counter()
        out_arr = sess.run(None, {in_name: tensor})[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)

    rss_mb, pss_mb = read_proc_mem_mb(os.getpid())
    logits = out_arr.reshape(-1)
    best_idx = int(np.argmax(logits))
    return {
        "intra_threads": intra_threads,
        "model_load_ms": round(load_ms, 2),
        "inference_ms": summarize(latencies),
        "rss_mb": round(rss_mb, 2),
        "pss_mb": round(pss_mb, 2),
        "class_id": best_idx,
        "confidence": round(float(logits[best_idx]), 6),
    }


def try_wasmtime_wasinn(wasmtime_bin: str, cold_n: int, warm_n: int) -> dict:
    """Compile wasinn-worker and test running it with wasmtime -S nn."""
    print("\n>>> Building workers/wasinn-worker (wasm32-wasip1)...")
    build = subprocess.run(
        ["cargo", "build", "--release", "--target", "wasm32-wasip1"],
        cwd=str(WASINN_DIR),
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        return {"status": "build_failed", "stderr": build.stderr[-800:]}

    wasm_bin = WASINN_DIR / "target/wasm32-wasip1/release/wasinn-worker.wasm"
    payload = json.dumps(json.loads(TENSOR_FILE.read_text()), separators=(",", ":"))

    # Probe whether wasmtime CLI supports -S nn
    probe_cmd = [
        wasmtime_bin, "run", "-S", "nn",
        "--dir", f"{MODELS_DIR}::/models",
        "--", str(wasm_bin), "--serve",
    ]
    proc = subprocess.Popen(
        probe_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    first_line = proc.stdout.readline()
    if not first_line:
        err = proc.stderr.read()
        proc.wait()
        return {
            "status": "unsupported_in_prebuilt_wasmtime_cli",
            "wasm_size_kb": round(wasm_bin.stat().st_size / 1024.0, 1),
            "stderr": err.strip()[:600],
        }

    # If it succeeded, measure warm inference & cold starts!
    for _ in range(3):
        proc.stdin.write(payload + "\n")
        proc.stdin.flush()
        _ = proc.stdout.readline()

    warm_infer = []
    last = {}
    for _ in range(warm_n):
        proc.stdin.write(payload + "\n")
        proc.stdin.flush()
        resp = json.loads(proc.stdout.readline().strip())
        warm_infer.append(float(resp["inference_ms"]))
        last = resp

    rss_mb, pss_mb = read_proc_mem_mb(proc.pid)
    proc.stdin.close()
    proc.wait()

    # Cold start trials
    cold_totals, cold_loads = [], []
    for _ in range(cold_n):
        t0 = time.perf_counter()
        p = subprocess.Popen(
            probe_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        b = json.loads(p.stdout.readline().strip())
        cold_totals.append((time.perf_counter() - t0) * 1000.0)
        cold_loads.append(float(b["load_ms"]))
        p.stdin.close()
        p.wait()

    return {
        "status": "ok",
        "wasm_size_kb": round(wasm_bin.stat().st_size / 1024.0, 1),
        "cold_total_ms": summarize(cold_totals),
        "cold_load_ms": summarize(cold_loads),
        "warm_inference_ms": summarize(warm_infer),
        "rss_mb": round(rss_mb, 2),
        "pss_mb": round(pss_mb, 2),
        "sample_output": last,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1 WASI-NN & native ONNX Runtime check")
    parser.add_argument("--cold-n", type=int, default=10)
    parser.add_argument("--warm-n", type=int, default=50)
    parser.add_argument("--wasmtime-bin", default=str(Path.home() / ".wasmtime/bin/wasmtime"))
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    print("=== GATE 1: NATIVE ONNX RUNTIME (WASI-NN BACKEND CEILING) ===")
    ort_1t = benchmark_native_ort(args.warm_n, intra_threads=1)
    ort_4t = benchmark_native_ort(args.warm_n, intra_threads=4)
    for label, r in [("ort_1thread", ort_1t), ("ort_4threads", ort_4t)]:
        im = r["inference_ms"]
        print(f"  {label:16s} | load={r['model_load_ms']:6.1f}ms | infer={im['mean']:6.2f}±{im['ci95']:4.2f}ms "
              f"(p50={im['p50']:6.2f}, p99={im['p99']:6.2f}) | RSS={r['rss_mb']:5.1f}MB | class={r['class_id']} ({r['confidence']:.4f})")

    print("\n=== GATE 1: WASMTIME WASI-NN GUEST PROBE ===")
    wasinn_res = try_wasmtime_wasinn(args.wasmtime_bin, args.cold_n, args.warm_n)
    print(json.dumps(wasinn_res, indent=2))

    out = {
        "native_onnxruntime_1t": ort_1t,
        "native_onnxruntime_4t": ort_4t,
        "wasmtime_wasinn": wasinn_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved WASI-NN results to: {args.out}")


if __name__ == "__main__":
    main()
