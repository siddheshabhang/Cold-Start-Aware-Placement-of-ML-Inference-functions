#!/usr/bin/env python3
"""
scripts/validate_parity.py
──────────────────────────
Runs both workers with the SAME input tensor and asserts they produce
identical top-1 class_id and confidence (within floating-point tolerance).

Usage:
    python3 scripts/validate_parity.py [--mode mock|file] [--oci-runtime crun|runc|docker]
                                       [--wasm-bin path/to/worker.wasm|.cwasm]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WASM = (
    PROJECT_ROOT
    / "workers/wasm-worker/target/wasm32-wasip1/release/wasm-worker.wasm"
)
DEFAULT_BUNDLE = PROJECT_ROOT / "oci-bundle"
MODELS_DIR     = PROJECT_ROOT / "models"
TEST_JSON      = MODELS_DIR / "smoke_test_input.json"


def run_wasm_worker(stdin_data: str, wasm_bin: Path) -> tuple[dict, float]:
    cmd = ["wasmtime", "run"]
    if wasm_bin.suffix == ".cwasm":
        cmd.append("--allow-precompiled")
    cmd += ["--dir", f"{MODELS_DIR}::/models", str(wasm_bin)]

    t0 = time.perf_counter()
    result = subprocess.run(
        cmd,
        input=stdin_data,
        capture_output=True,
        text=True,
        timeout=120,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if result.returncode != 0:
        print("WASM stderr:", result.stderr, file=sys.stderr)
        raise RuntimeError(f"wasm-worker exited {result.returncode}")
    return json.loads(result.stdout.strip()), wall_ms


def run_oci_worker(stdin_data: str, oci_runtime: str, bundle_dir: Path) -> tuple[dict, float]:
    if oci_runtime in ("crun", "runc"):
        cid = f"parity-{os.getpid()}-{int(time.time()*1000)}"
        cmd = ["sudo", oci_runtime, "run", "--bundle", str(bundle_dir), cid]
    else:
        cmd = [
            "docker", "run", "--rm", "-i",
            "-v", f"{MODELS_DIR}:/models:ro",
            "oci-worker:latest",
        ]

    t0 = time.perf_counter()
    result = subprocess.run(
        cmd,
        input=stdin_data,
        capture_output=True,
        text=True,
        timeout=120,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if result.returncode != 0:
        print("OCI stderr:", result.stderr, file=sys.stderr)
        raise RuntimeError(f"oci-worker ({oci_runtime}) exited {result.returncode}")
    return json.loads(result.stdout.strip()), wall_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate WASM vs OCI output parity")
    parser.add_argument("--mode", choices=["mock", "file"], default="file")
    parser.add_argument("--input", type=Path, default=TEST_JSON)
    parser.add_argument("--wasm-bin", type=Path, default=DEFAULT_WASM)
    parser.add_argument("--oci-runtime", choices=["crun", "runc", "docker"], default="crun")
    parser.add_argument("--oci-bundle", type=Path, default=DEFAULT_BUNDLE)
    args = parser.parse_args()

    if args.mode == "mock":
        stdin_data = '{"mock":true}\n'
        print("▶  Using mock (zero-tensor) input")
    else:
        if not args.input.exists():
            print(f"❌  Input file not found: {args.input}", file=sys.stderr)
            sys.exit(1)
        stdin_data = args.input.read_text()
        print(f"▶  Using input file: {args.input}")

    print(f"\n── WASM Worker ({args.wasm_bin.name}) ───────────────────────")
    wasm_out, wasm_wall_ms = run_wasm_worker(stdin_data, args.wasm_bin)
    print(json.dumps(wasm_out, indent=2))

    print(f"\n── OCI Worker ({args.oci_runtime}) ──────────────────────────")
    oci_out, oci_wall_ms = run_oci_worker(stdin_data, args.oci_runtime, args.oci_bundle)
    print(json.dumps(oci_out, indent=2))

    print("\n── Parity Check ─────────────────────────────────────────")
    ok = True

    if wasm_out["class_id"] != oci_out["class_id"]:
        print(f"❌  class_id mismatch: WASM={wasm_out['class_id']}  OCI={oci_out['class_id']}")
        ok = False
    else:
        print(f"✅  class_id match: {wasm_out['class_id']} ({wasm_out['label']})")

    conf_diff = abs(wasm_out["confidence"] - oci_out["confidence"])
    if conf_diff > 1e-4:
        print(f"❌  confidence diff too large: {conf_diff:.6f}")
        ok = False
    else:
        print(f"✅  confidence match within 1e-4: Δ={conf_diff:.8f}")

    print(f"\nWASM — wall: {wasm_wall_ms:.1f} ms | inference: {wasm_out['inference_ms']:.1f} ms")
    print(f"OCI  — wall: {oci_wall_ms:.1f} ms | inference: {oci_out['inference_ms']:.1f} ms")
    print(f"Inference speed ratio (WASM / OCI): {wasm_out['inference_ms']/oci_out['inference_ms']:.2f}x")

    if not ok:
        print("\n❌  PARITY FAILED — workers produce different outputs!")
        sys.exit(1)
    else:
        print("\n✅  PARITY PASSED — both workers agree on top-1 class.")


if __name__ == "__main__":
    main()
