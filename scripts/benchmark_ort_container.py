#!/usr/bin/env python3
"""
scripts/benchmark_ort_container.py
──────────────────────────────────
Item 5 baseline: measures a production ONNX Runtime container inside
`containerd + runc` (ubuntu:24.04 rootfs + bind-mounted Python venv/onnxruntime
and /models), reporting:
  - Cold-start breakdown (n=30): total, runtime+python init, ORT model load, /proc RSS & PSS
  - Warm inference (n=50, real tensor): 1-thread and 4-thread ONNX Runtime inside containerd

Usage (on Linux VM):
    sudo .venv/bin/python scripts/benchmark_ort_container.py --cold-n 30 --warm-n 50
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
TENSOR_FILE  = MODELS_DIR / "smoke_test_input.json"
ORT_SCRIPT   = PROJECT_ROOT / "workers/ort-worker/serve_ort.py"
VENV_DIR     = PROJECT_ROOT / ".venv"
OUT_JSON     = PROJECT_ROOT / "benchmark/results/gate1_ort_container.json"
BASE_IMAGE   = "docker.io/library/ubuntu:24.04"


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


def query_ctr_task_pid(cid: str) -> int:
    res = subprocess.run(["ctr", "tasks", "ls"], capture_output=True, text=True, timeout=5)
    if res.returncode != 0:
        return 0
    for line in res.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[0] == cid:
            try:
                return int(parts[1])
            except ValueError:
                return 0
    return 0


def summarize(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"n": 0}
    s = sorted(values)
    mean = statistics.fmean(s)
    std = statistics.stdev(s) if n > 1 else 0.0
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci95 = t_crit * std / math.sqrt(n) if n > 1 else 0.0

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(p / 100.0 * n)) - 1))
        return s[idx]

    return {
        "n": n,
        "mean": round(mean, 2),
        "std": round(std, 2),
        "ci95": round(ci95, 2),
        "ci_method": f"Student-t (df={n-1}, alpha=0.05)",
        "p50": round(pct(50), 2),
        "p95": round(pct(95), 2),
        "p99": round(pct(99), 2),
    }


def ensure_ubuntu_image() -> None:
    check = subprocess.run(["ctr", "images", "ls", "-q"], capture_output=True, text=True)
    if BASE_IMAGE in check.stdout.splitlines():
        print(f">>> Base image already cached in containerd: {BASE_IMAGE}")
        return
    print(f">>> Pulling {BASE_IMAGE} into containerd...")
    subprocess.run(["ctr", "images", "pull", BASE_IMAGE], check=True)


def build_ctr_ort_cmd(cid: str, threads: int) -> list[str]:
    return [
        "ctr", "run", "--rm",
        "--runtime", "io.containerd.runc.v2",
        "--mount", f"type=bind,src={MODELS_DIR},dst=/models,options=rbind:ro",
        "--mount", f"type=bind,src={ORT_SCRIPT},dst=/app/serve_ort.py,options=rbind:ro",
        "--mount", f"type=bind,src={VENV_DIR},dst=/venv,options=rbind:ro",
        "--mount", "type=bind,src=/usr/bin/python3.12,dst=/usr/bin/python3.12,options=rbind:ro",
        "--mount", "type=bind,src=/usr/lib/python3.12,dst=/usr/lib/python3.12,options=rbind:ro",
        "--mount", "type=bind,src=/usr/lib/x86_64-linux-gnu,dst=/usr/lib/x86_64-linux-gnu,options=rbind:ro",
        "--env", "PYTHONPATH=/venv/lib/python3.12/site-packages",
        BASE_IMAGE,
        cid,
        "/usr/bin/python3.12", "/app/serve_ort.py", "--serve", f"--threads={threads}",
    ]


def cleanup_ctr(cid: str) -> None:
    subprocess.run(["ctr", "tasks", "kill", "-s", "SIGKILL", cid], capture_output=True)
    subprocess.run(["ctr", "tasks", "delete", "-f", cid], capture_output=True)
    subprocess.run(["ctr", "containers", "rm", cid], capture_output=True)


def run_cold_trial(cid: str, threads: int) -> dict:
    cmd = build_ctr_ort_cmd(cid, threads)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = proc.stdout.readline()
        total_ms = (time.perf_counter() - t0) * 1000.0
        if not line:
            raise RuntimeError(f"ort container exited before ready: {proc.stderr.read()}")
        banner = json.loads(line.strip())
        load_ms = float(banner.get("load_ms", 0.0))
        pid = query_ctr_task_pid(cid)
        rss_mb, pss_mb = read_proc_mem_mb(pid) if pid > 0 else (0.0, 0.0)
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
        cleanup_ctr(cid)


def run_warm_trials(cid: str, threads: int, payload: str, warm_n: int) -> dict:
    cmd = build_ctr_ort_cmd(cid, threads)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        if not proc.stdout.readline():
            raise RuntimeError(f"ort container failed to start: {proc.stderr.read()}")
        for _ in range(3):
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
            _ = proc.stdout.readline()

        e2e_list, infer_list = [], []
        last = {}
        for _ in range(warm_n):
            t0 = time.perf_counter()
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline().strip())
            e2e_list.append((time.perf_counter() - t0) * 1000.0)
            infer_list.append(float(resp["inference_ms"]))
            last = resp

        pid = query_ctr_task_pid(cid)
        rss_mb, pss_mb = read_proc_mem_mb(pid) if pid > 0 else (0.0, 0.0)
        return {
            "threads": threads,
            "e2e_ms": summarize(e2e_list),
            "inference_ms": summarize(infer_list),
            "rss_mb": round(rss_mb, 2),
            "pss_mb": round(pss_mb, 2),
            "sample_output": last,
        }
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait()
        cleanup_ctr(cid)


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX Runtime containerd+runc baseline benchmark")
    parser.add_argument("--cold-n", type=int, default=30)
    parser.add_argument("--warm-n", type=int, default=50)
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    ensure_ubuntu_image()
    payload = json.dumps(json.loads(TENSOR_FILE.read_text()), separators=(",", ":"))

    results: dict = {"cold_start": {}, "warm_inference": {}}

    print(f"\n=== ONNX RUNTIME CONTAINERD+RUNC COLD START (n={args.cold_n}) ===")
    trials = [run_cold_trial(f"ort-cold-{os.getpid()}-{i}", threads=1) for i in range(args.cold_n)]
    cs = {
        "total_cold_ms": summarize([t["total_cold_ms"] for t in trials]),
        "runtime_init_ms": summarize([t["runtime_init_ms"] for t in trials]),
        "model_load_ms": summarize([t["model_load_ms"] for t in trials]),
        "rss_mb": summarize([t["rss_mb"] for t in trials]),
        "pss_mb": summarize([t["pss_mb"] for t in trials]),
    }
    results["cold_start"]["containerd_ort_1t"] = cs
    tc, ri, ml, rs, ps = cs["total_cold_ms"], cs["runtime_init_ms"], cs["model_load_ms"], cs["rss_mb"], cs["pss_mb"]
    print(f"  containerd_ort_1t  | cold={tc['mean']:6.1f}±{tc['ci95']:4.1f}ms (p50={tc['p50']:6.1f}, p99={tc['p99']:6.1f}) "
          f"[init={ri['mean']:5.1f} + load={ml['mean']:5.1f}] | RSS={rs['mean']:5.1f}MB PSS={ps['mean']:5.1f}MB")

    print(f"\n=== ONNX RUNTIME CONTAINERD+RUNC WARM INFERENCE (n={args.warm_n}, REAL TENSOR) ===")
    for th in (1, 4):
        wres = run_warm_trials(f"ort-warm-{th}t-{os.getpid()}", th, payload, args.warm_n)
        results["warm_inference"][f"containerd_ort_{th}t"] = wres
        im = wres["inference_ms"]
        print(f"  containerd_ort_{th}t  | infer={im['mean']:6.2f}±{im['ci95']:4.2f}ms (p50={im['p50']:6.2f}, p99={im['p99']:6.2f}) "
              f"| RSS={wres['rss_mb']:5.1f}MB PSS={wres['pss_mb']:5.1f}MB | class={wres['sample_output']['class_id']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved ONNX Runtime container results to: {args.out}")


if __name__ == "__main__":
    main()
