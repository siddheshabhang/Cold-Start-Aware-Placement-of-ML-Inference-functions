#!/usr/bin/env python3
"""
scripts/benchmark_containerd.py
───────────────────────────────
Gate 1 Point 2 completion: measures container cold-start latency through
containerd (`ctr run`) with both `crun` and `runc`, so we have the full ladder:
  - direct crun / runc (from benchmark_gate1.py)
  - containerd + crun  (snapshotter + overlayfs + shim + crun)
  - containerd + runc  (snapshotter + overlayfs + shim + runc)

Usage (on Linux VM):
    sudo .venv/bin/python scripts/benchmark_containerd.py --cold-n 30 --warm-n 50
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
MODELS_DIR   = PROJECT_ROOT / "models"
TENSOR_FILE  = MODELS_DIR / "smoke_test_input.json"
OCI_BIN      = PROJECT_ROOT / "oci-bundle/rootfs/usr/local/bin/oci-worker"
OUT_JSON     = PROJECT_ROOT / "benchmark/results/gate1_containerd.json"
BASE_IMAGE   = "docker.io/library/alpine:3.21"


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


def ensure_alpine_image() -> None:
    check = subprocess.run(["ctr", "images", "ls", "-q"], capture_output=True, text=True)
    if BASE_IMAGE in check.stdout.splitlines():
        print(f">>> Base image already cached in containerd: {BASE_IMAGE}")
        return
    print(f">>> Pulling {BASE_IMAGE} into containerd...")
    res = subprocess.run(["ctr", "images", "pull", BASE_IMAGE], check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to pull {BASE_IMAGE} via ctr")


def build_ctr_cmd(cid: str, runc_binary: str | None) -> list[str]:
    cmd = [
        "ctr", "run", "--rm",
        "--runtime", "io.containerd.runc.v2",
    ]
    if runc_binary:
        cmd += ["--runc-binary", runc_binary]
    cmd += [
        "--mount", f"type=bind,src={MODELS_DIR},dst=/models,options=rbind:ro",
        "--mount", f"type=bind,src={OCI_BIN},dst=/usr/local/bin/oci-worker,options=rbind:ro",
        BASE_IMAGE,
        cid,
        "/usr/local/bin/oci-worker", "--serve",
    ]
    return cmd


def cleanup_ctr(cid: str) -> None:
    subprocess.run(["ctr", "tasks", "kill", "-s", "SIGKILL", cid], capture_output=True)
    subprocess.run(["ctr", "tasks", "delete", "-f", cid], capture_output=True)
    subprocess.run(["ctr", "containers", "rm", cid], capture_output=True)


def run_cold_trial(name: str, runc_binary: str | None, cid: str) -> dict:
    cmd = build_ctr_cmd(cid, runc_binary)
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
            raise RuntimeError(f"{name} exited before ready: {err}")
        banner = json.loads(line.strip())
        if banner.get("status") != "ready":
            raise RuntimeError(f"{name} unexpected banner: {line}")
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


def run_warm_trials(name: str, runc_binary: str | None, cid: str, payload: str, warm_n: int) -> dict:
    cmd = build_ctr_cmd(cid, runc_binary)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        banner = proc.stdout.readline()
        if not banner:
            raise RuntimeError(f"{name} failed to start: {proc.stderr.read()}")

        for _ in range(3):
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
            _ = proc.stdout.readline()

        e2e_list, infer_list = [], []
        last_resp = {}
        for _ in range(warm_n):
            t0 = time.perf_counter()
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
            resp_line = proc.stdout.readline()
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            resp = json.loads(resp_line.strip())
            e2e_list.append(e2e_ms)
            infer_list.append(float(resp["inference_ms"]))
            last_resp = resp

        pid = query_ctr_task_pid(cid)
        rss_mb, pss_mb = read_proc_mem_mb(pid) if pid > 0 else (0.0, 0.0)
        return {
            "e2e_ms": summarize(e2e_list),
            "inference_ms": summarize(infer_list),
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
        cleanup_ctr(cid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1 containerd (ctr) cold-start & warm benchmark")
    parser.add_argument("--cold-n", type=int, default=30)
    parser.add_argument("--warm-n", type=int, default=50)
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    if not OCI_BIN.exists():
        print(f"ERROR: Static oci-worker not found at {OCI_BIN}. Run build_linux_workers.sh first.", file=sys.stderr)
        sys.exit(1)
    if not TENSOR_FILE.exists():
        print(f"ERROR: Real tensor missing at {TENSOR_FILE}.", file=sys.stderr)
        sys.exit(1)

    ensure_alpine_image()
    payload = json.dumps(json.loads(TENSOR_FILE.read_text()), separators=(",", ":"))

    results: dict = {
        "system": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "base_image": BASE_IMAGE,
            "cold_n": args.cold_n,
            "warm_n": args.warm_n,
        },
        "cold_start": {},
        "warm_inference": {},
    }

    configs = [
        ("containerd_runc", None),
        ("containerd_crun", "/usr/bin/crun"),
    ]

    print(f"\n=== GATE 1 CONTAINERD (ctr) COLD-START BENCHMARK (n={args.cold_n}) ===")
    working_warm_cfg: tuple[str, str | None] | None = None
    for name, runc_bin in configs:
        try:
            trials = []
            for i in range(args.cold_n):
                cid = f"gate1-{name}-{os.getpid()}-{i}"
                trials.append(run_cold_trial(name, runc_bin, cid))
            summary = {
                "total_cold_ms": summarize([t["total_cold_ms"] for t in trials]),
                "runtime_init_ms": summarize([t["runtime_init_ms"] for t in trials]),
                "model_load_ms": summarize([t["model_load_ms"] for t in trials]),
                "rss_mb": summarize([t["rss_mb"] for t in trials]),
                "pss_mb": summarize([t["pss_mb"] for t in trials]),
            }
            results["cold_start"][name] = summary
            if working_warm_cfg is None:
                working_warm_cfg = (name, runc_bin)
            tc = summary["total_cold_ms"]
            ri = summary["runtime_init_ms"]
            ml = summary["model_load_ms"]
            rs = summary["rss_mb"]
            ps = summary["pss_mb"]
            print(f"  {name:18s} | cold={tc['mean']:6.1f}±{tc['ci95']:4.1f}ms (p50={tc['p50']:6.1f}, p99={tc['p99']:6.1f}) "
                  f"[init={ri['mean']:5.1f} + load={ml['mean']:5.1f}] | RSS={rs['mean']:5.1f}MB PSS={ps['mean']:5.1f}MB")
        except Exception as exc:
            print(f"  {name:18s} | SKIPPED ({exc})")
            results["cold_start"][name] = {"error": str(exc)}

    if working_warm_cfg is not None:
        wname, wrunc = working_warm_cfg
        print(f"\n=== GATE 1 CONTAINERD WARM INFERENCE (n={args.warm_n}, REAL TENSOR) ===")
        cid = f"gate1-warm-ctr-{os.getpid()}"
        wres = run_warm_trials(wname, wrunc, cid, payload, args.warm_n)
        results["warm_inference"][wname] = wres
        im = wres["inference_ms"]
        print(f"  {wname:18s} | infer={im['mean']:6.1f}±{im['ci95']:4.1f}ms (p50={im['p50']:6.1f}, p99={im['p99']:6.1f}) "
              f"| RSS={wres['rss_mb']:5.1f}MB | class={wres['sample_output']['class_id']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved containerd results to: {args.out}")


if __name__ == "__main__":
    main()
