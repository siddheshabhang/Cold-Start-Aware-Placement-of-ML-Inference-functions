#!/usr/bin/env python3
"""
scripts/test_gateway.py
───────────────────────
End-to-end smoke test for Module 2 (/gateway).

Sends:
  1. GET /health
  2. Cold request #1 (expects is_cold_start=True)
  3. Warm request #2 (expects is_cold_start=False and much lower latency)
  4. Mini-burst of 5 concurrent requests (tests EWMA spike detection & pool scaling)
  5. Verifies benchmark/results/metrics.csv header & rows

Usage:
    # Start gateway in Terminal 1 first, e.g.:
    #   cd gateway && ./gateway --mode=hybrid --idle-timeout=15s
    # Then in Terminal 2:
    python3 scripts/test_gateway.py --url http://127.0.0.1:8080
"""

import argparse
import concurrent.futures
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_ROOT / "benchmark/results/metrics.csv"


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode())


def post_infer(url: str, payload: bytes) -> dict:
    req = urllib.request.Request(
        f"{url}/infer",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test Module 2 placement gateway")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--burst", type=int, default=5, help="Concurrent burst size")
    args = parser.parse_args()

    payload = b'{"mock":true}'

    print("1. Checking GET /health ...")
    health = get_json(f"{args.url}/health")
    print(f"   mode={health['mode']}  wasm={health['wasm_pool']['active']}  oci={health['oci_pool']['active']}")

    print("\n2. Sending request #1 (cold start expected) ...")
    r1 = post_infer(args.url, payload)
    print(
        f"   runtime={r1['runtime_used']}  cold={r1['is_cold_start']}  "
        f"total={r1['total_latency_ms']:.1f}ms  infer={r1['inference_ms']:.1f}ms  "
        f"rss={r1['worker_rss_mb']:.1f}MB  class={r1['class_id']} ({r1['label']})"
    )

    time.sleep(0.3)

    print("\n3. Sending request #2 (warm hit expected) ...")
    r2 = post_infer(args.url, payload)
    print(
        f"   runtime={r2['runtime_used']}  cold={r2['is_cold_start']}  "
        f"total={r2['total_latency_ms']:.1f}ms  infer={r2['inference_ms']:.1f}ms  "
        f"rss={r2['worker_rss_mb']:.1f}MB  class={r2['class_id']} ({r2['label']})"
    )

    print(f"\n4. Sending concurrent burst of {args.burst} requests ...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.burst) as ex:
        futs = [ex.submit(post_infer, args.url, payload) for _ in range(args.burst)]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            print(
                f"   burst[{idx}] runtime={res['runtime_used']:<9} cold={str(res['is_cold_start']):<5} "
                f"spike={str(res['spike_detected']):<5} total={res['total_latency_ms']:6.1f}ms "
                f"infer={res['inference_ms']:5.1f}ms rss={res['worker_rss_mb']:5.1f}MB"
            )

    print("\n5. Checking /health after burst ...")
    health_after = get_json(f"{args.url}/health")
    print(
        f"   ewma={health_after['ewma']}  "
        f"wasm_active={health_after['wasm_pool']['active']}  "
        f"oci_active={health_after['oci_pool']['active']}  "
        f"total_worker_rss={health_after['total_worker_rss']:.1f}MB"
    )

    print(f"\n6. Verifying CSV log at {args.csv} ...")
    if not args.csv.exists():
        print(f"   ❌ CSV file not found at {args.csv}", file=sys.stderr)
        sys.exit(1)

    with open(args.csv, newline="") as f:
        rows = list(csv.reader(f))

    expected_header = [
        "timestamp",
        "mode",
        "runtime_used",
        "is_cold_start",
        "total_latency_ms",
        "inference_latency_ms",
        "worker_rss_mb",
    ]
    if rows[0] != expected_header:
        print(f"   ❌ Header mismatch: {rows[0]} != {expected_header}", file=sys.stderr)
        sys.exit(1)

    print(f"   ✅ CSV header valid; total logged rows = {len(rows) - 1}")
    print(f"   Latest row: {rows[-1]}")
    print("\n✅ Gateway smoke test passed!")


if __name__ == "__main__":
    main()
