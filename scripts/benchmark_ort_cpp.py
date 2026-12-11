#!/usr/bin/env python3
"""
scripts/benchmark_ort_cpp.py
────────────────────────────
Item 5: Builds and benchmarks a native C++17 ONNX Runtime worker inside a
slim OCI container (`docker.io/library/debian:bookworm-slim` via containerd+runc,
zero Python interpreter overhead!) and compares it directly against the Python
ONNX Runtime container on ubuntu:24.04.

Usage (on Linux VM):
    sudo .venv/bin/python scripts/benchmark_ort_cpp.py --cold-n 30 --warm-n 50
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
TENSOR_FILE  = MODELS_DIR / "smoke_test_input.json"
CPP_DIR      = PROJECT_ROOT / "workers/ort-cpp-worker"
ORT_DIR      = CPP_DIR / "ort-sdk"
CPP_BIN      = CPP_DIR / "ort-cpp-worker"
OUT_JSON     = PROJECT_ROOT / "benchmark/results/gate1_ort_cpp.json"
SLIM_IMAGE   = "docker.io/library/debian:trixie-slim"
ORT_VER      = "latest"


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


def build_ort_cpp() -> str:
    ort_ver = "1.19.2"
    if not (ORT_DIR / "include" / "onnxruntime_c_api.h").exists() or not (ORT_DIR / "lib" / "libonnxruntime.so").exists():
        shutil.rmtree(ORT_DIR, ignore_errors=True)
        (ORT_DIR / "include").mkdir(parents=True, exist_ok=True)
        (ORT_DIR / "lib").mkdir(parents=True, exist_ok=True)
        nupkg = CPP_DIR / "ort.nupkg"
        downloaded = False
        for ver in ("1.20.1", "1.19.2", "1.18.1"):
            url = f"https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/{ver}/microsoft.ml.onnxruntime.{ver}.nupkg"
            print(f">>> Downloading official Microsoft ONNX Runtime C/C++ SDK v{ver} from NuGet...")
            res = subprocess.run(["curl", "-fL", "--progress-bar", "-o", str(nupkg), url])
            if res.returncode == 0 and nupkg.exists() and nupkg.stat().st_size > 1_000_000:
                ort_ver = ver
                downloaded = True
                break
            nupkg.unlink(missing_ok=True)
        if not downloaded:
            raise RuntimeError("Failed to download Microsoft.ML.OnnxRuntime from NuGet")

        print(f">>> Extracting headers and linux-x64 libonnxruntime.so (v{ort_ver})...")
        with zipfile.ZipFile(nupkg, "r") as zf:
            for member in zf.namelist():
                if member.startswith("build/native/include/") and not member.endswith("/"):
                    dst = ORT_DIR / "include" / Path(member).name
                    dst.write_bytes(zf.read(member))
                elif member.startswith("runtimes/linux-x64/native/") and not member.endswith("/"):
                    dst = ORT_DIR / "lib" / Path(member).name
                    dst.write_bytes(zf.read(member))
        nupkg.unlink(missing_ok=True)
        # Ensure libonnxruntime.so exists (create symlink if versioned .so was extracted)
        so_path = ORT_DIR / "lib" / "libonnxruntime.so"
        if not so_path.exists():
            cands = sorted((ORT_DIR / "lib").glob("libonnxruntime.so*"))
            if cands:
                shutil.copy2(cands[0], so_path)
    else:
        ort_ver = "cached"

    # NuGet ships unversioned libonnxruntime.so whose ELF SONAME is libonnxruntime.so.1;
    # ensure the relative SONAME symlink exists inside /opt/ort/lib for the dynamic loader.
    so1_path = ORT_DIR / "lib" / "libonnxruntime.so.1"
    if not so1_path.exists() and (ORT_DIR / "lib" / "libonnxruntime.so").exists():
        so1_path.symlink_to("libonnxruntime.so")

    print(">>> Compiling native C++17 ort-cpp-worker...")
    subprocess.run([
        "g++", "-O3", "-std=c++17",
        "-static-libstdc++", "-static-libgcc",
        f"-I{ORT_DIR}/include",
        str(CPP_DIR / "main.cpp"),
        f"-L{ORT_DIR}/lib",
        "-lonnxruntime",
        "-Wl,-rpath,/opt/ort/lib",
        "-o", str(CPP_BIN),
    ], check=True)
    print(f"    Built {CPP_BIN} ({CPP_BIN.stat().st_size / 1024:.1f} KB)")
    return ort_ver


def ensure_slim_image() -> None:
    check = subprocess.run(["ctr", "images", "ls", "-q"], capture_output=True, text=True)
    if SLIM_IMAGE in check.stdout.splitlines():
        print(f">>> Slim image already cached in containerd: {SLIM_IMAGE}")
        return
    print(f">>> Pulling {SLIM_IMAGE} into containerd...")
    subprocess.run(["ctr", "images", "pull", SLIM_IMAGE], check=True)


def build_ctr_cpp_cmd(cid: str, threads: int) -> list[str]:
    return [
        "ctr", "run", "--rm",
        "--runtime", "io.containerd.runc.v2",
        "--mount", f"type=bind,src={MODELS_DIR},dst=/models,options=rbind:ro",
        "--mount", f"type=bind,src={CPP_BIN},dst=/usr/local/bin/ort-cpp-worker,options=rbind:ro",
        "--mount", f"type=bind,src={ORT_DIR}/lib,dst=/opt/ort/lib,options=rbind:ro",
        "--env", "LD_LIBRARY_PATH=/opt/ort/lib",
        SLIM_IMAGE,
        cid,
        "/usr/local/bin/ort-cpp-worker", "--serve", f"--threads={threads}",
    ]


def cleanup_ctr(cid: str) -> None:
    subprocess.run(["ctr", "tasks", "kill", "-s", "SIGKILL", cid], capture_output=True)
    subprocess.run(["ctr", "tasks", "delete", "-f", cid], capture_output=True)
    subprocess.run(["ctr", "containers", "rm", cid], capture_output=True)


def run_cold_trial(cid: str, threads: int) -> dict:
    cmd = build_ctr_cpp_cmd(cid, threads)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = proc.stdout.readline()
        total_ms = (time.perf_counter() - t0) * 1000.0
        if not line:
            raise RuntimeError(f"ort-cpp exited before ready: {proc.stderr.read()}")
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
    cmd = build_ctr_cpp_cmd(cid, threads)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        if not proc.stdout.readline():
            raise RuntimeError(f"ort-cpp failed to start: {proc.stderr.read()}")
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
    parser = argparse.ArgumentParser(description="Native C++ ONNX Runtime slim container benchmark")
    parser.add_argument("--cold-n", type=int, default=30)
    parser.add_argument("--warm-n", type=int, default=50)
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    ort_ver = build_ort_cpp()
    ensure_slim_image()
    payload = json.dumps(json.loads(TENSOR_FILE.read_text()), separators=(",", ":"))

    results: dict = {"image": SLIM_IMAGE, "ort_version": ort_ver, "cold_start": {}, "warm_inference": {}}

    print(f"\n=== C++ ONNX RUNTIME SLIM CONTAINER COLD START (n={args.cold_n}, {SLIM_IMAGE}) ===")
    trials = [run_cold_trial(f"ortcpp-cold-{os.getpid()}-{i}", threads=1) for i in range(args.cold_n)]
    cs = {
        "total_cold_ms": summarize([t["total_cold_ms"] for t in trials]),
        "runtime_init_ms": summarize([t["runtime_init_ms"] for t in trials]),
        "model_load_ms": summarize([t["model_load_ms"] for t in trials]),
        "rss_mb": summarize([t["rss_mb"] for t in trials]),
        "pss_mb": summarize([t["pss_mb"] for t in trials]),
    }
    results["cold_start"]["containerd_ort_cpp_1t"] = cs
    tc, ri, ml, rs, ps = cs["total_cold_ms"], cs["runtime_init_ms"], cs["model_load_ms"], cs["rss_mb"], cs["pss_mb"]
    print(f"  containerd_ort_cpp_1t | cold={tc['mean']:6.1f}±{tc['ci95']:4.1f}ms (p50={tc['p50']:6.1f}, p99={tc['p99']:6.1f}) "
          f"[init={ri['mean']:5.1f} + load={ml['mean']:5.1f}] | RSS={rs['mean']:5.1f}MB PSS={ps['mean']:5.1f}MB")

    print(f"\n=== C++ ONNX RUNTIME SLIM CONTAINER WARM INFERENCE (n={args.warm_n}, REAL TENSOR) ===")
    for th in (1, 4):
        wres = run_warm_trials(f"ortcpp-warm-{th}t-{os.getpid()}", th, payload, args.warm_n)
        results["warm_inference"][f"containerd_ort_cpp_{th}t"] = wres
        im = wres["inference_ms"]
        print(f"  containerd_ort_cpp_{th}t | infer={im['mean']:6.2f}±{im['ci95']:4.2f}ms (p50={im['p50']:6.2f}, p99={im['p99']:6.2f}) "
              f"| RSS={wres['rss_mb']:5.1f}MB PSS={wres['pss_mb']:5.1f}MB | class={wres['sample_output']['class_id']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved C++ ONNX Runtime slim container results to: {args.out}")


if __name__ == "__main__":
    main()
