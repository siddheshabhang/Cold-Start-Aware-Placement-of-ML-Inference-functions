#!/usr/bin/env python3
"""
benchmark/generate_trace.py
───────────────────────────
Generates a reproducible, bursty serverless invocation trace in BOTH:
  1. Exact Microsoft Azure Functions public trace CSV schema:
       HashOwner,HashApp,HashFunction,Trigger,1,2,...,M
  2. Sub-second replay schedule CSV for deterministic paired experiments:
       offset_sec,phase,function_id
  3. Phase metadata JSON (`*_phases.json`) marking exact steady vs. bursty
     intervals so plot_results.py can compute steady vs. bursty throughput
     without modifying the gateway's 7-column CSV schema.

Usage:
    python3 benchmark/generate_trace.py --duration-min 5 --seed 42
    python3 benchmark/generate_trace.py --duration-min 2 --seed 42   # quick run
"""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = PROJECT_ROOT / "benchmark/traces"


def exp_interarrival(rng: random.Random, rate_rps: float) -> float:
    """Sample exponential inter-arrival time (Poisson process)."""
    u = max(rng.random(), 1e-9)
    return -math.log(u) / rate_rps


def build_schedule(duration_min: int, seed: int, idle_gap_sec: float) -> tuple[list[dict], list[dict]]:
    """
    Construct a realistic multi-regime serverless workload tailored to an
    8 GB ARM64 node with scale-to-zero idle timeout (~15s).

    Each 60-second cycle alternates:
      - Minute 1 (0-60s):   Cold-start spike -> sustained steady warm load
      - Minute 2 (60-120s): Steady warm load + mid-load flash burst
      - Minute 3 (120-180s): Idle lull (> idle_timeout -> scale-to-zero) -> sharp cold burst -> steady recovery
      - Minute 4 (180-240s): Steady warm load -> second flash burst
      - Minute 5+ (240s+):   Idle lull -> final cold burst -> steady tail
    """
    rng = random.Random(seed)
    total_sec = duration_min * 60.0
    events: list[dict] = []
    phases: list[dict] = []

    def add_burst(t_start: float, count: int, span_sec: float, label: str) -> None:
        if t_start >= total_sec:
            return
        t_end = min(t_start + span_sec, total_sec)
        phases.append({"start_sec": round(t_start, 3), "end_sec": round(t_end, 3), "phase": "bursty", "label": label})
        # Clustered arrivals inside span_sec (high instantaneous req/s)
        offsets = sorted(rng.uniform(0.0, max(t_end - t_start, 0.1)) for _ in range(count))
        for off in offsets:
            events.append({"offset_sec": round(t_start + off, 4), "phase": "bursty", "function_id": "mobilenetv2"})

    def add_steady(t_start: float, t_end: float, rate_rps: float, label: str) -> None:
        if t_start >= total_sec:
            return
        t_end = min(t_end, total_sec)
        if t_end <= t_start:
            return
        phases.append({"start_sec": round(t_start, 3), "end_sec": round(t_end, 3), "phase": "steady", "label": label})
        t = t_start
        while True:
            t += exp_interarrival(rng, rate_rps)
            if t >= t_end:
                break
            events.append({"offset_sec": round(t, 4), "phase": "steady", "function_id": "mobilenetv2"})

    if duration_min <= 2:
        # Compact 2-minute trace covering every regime (cold spike, steady, lull, cold spike, flash burst)
        add_burst(0.5, count=10, span_sec=1.6, label="cold_spike_1")
        add_steady(4.0, 42.0, rate_rps=2.5, label="steady_1")
        # Idle lull from 42s -> 42 + idle_gap_sec (forces scale-to-zero)
        t_resume = 42.0 + idle_gap_sec
        add_burst(t_resume, count=12, span_sec=1.8, label="cold_spike_2")
        add_steady(t_resume + 4.0, t_resume + 34.0, rate_rps=2.8, label="steady_2")
        add_burst(t_resume + 35.0, count=10, span_sec=1.5, label="flash_burst_1")
        add_steady(t_resume + 39.0, total_sec - 1.0, rate_rps=2.2, label="steady_3")
    else:
        # Full 5-to-10-minute Azure-style multi-cycle trace
        t = 0.0
        cycle = 0
        while t < total_sec - 5.0:
            cycle += 1
            # 1. Cold-start spike (after start or after previous scale-to-zero lull)
            add_burst(t + 0.5, count=12, span_sec=1.8, label=f"cold_spike_{cycle}")
            # 2. Steady sustained phase (warm OCI shines here)
            steady_a_start = t + 4.0
            steady_a_end = min(t + 46.0, total_sec)
            add_steady(steady_a_start, steady_a_end, rate_rps=2.8, label=f"steady_{cycle}a")

            if t + 50.0 >= total_sec:
                break

            # 3. Mid-load flash burst (warm OCI busy -> hybrid spills excess burst to WASM)
            add_burst(t + 47.0, count=14, span_sec=1.8, label=f"flash_burst_{cycle}")
            steady_b_start = t + 51.0
            steady_b_end = min(t + 92.0, total_sec)
            add_steady(steady_b_start, steady_b_end, rate_rps=3.0, label=f"steady_{cycle}b")

            # 4. Idle lull (> idle_timeout) to trigger scale-to-zero before next cycle
            t = steady_b_end + idle_gap_sec

    events.sort(key=lambda e: e["offset_sec"])
    return events, phases


def write_azure_minute_csv(path: Path, events: list[dict], duration_min: int) -> None:
    """Write per-minute invocation counts in the exact Azure Functions 2019 CSV schema."""
    counts = [0] * duration_min
    for ev in events:
        minute_idx = min(int(ev["offset_sec"] // 60), duration_min - 1)
        counts[minute_idx] += 1

    owner = hashlib.sha256(b"mtech-edge-ai-owner").hexdigest()
    app = hashlib.sha256(b"ml-inference-app").hexdigest()
    func = hashlib.sha256(b"mobilenetv2-int8").hexdigest()

    header = ["HashOwner", "HashApp", "HashFunction", "Trigger"] + [str(i) for i in range(1, duration_min + 1)]
    row = [owner, app, func, "http"] + [str(c) for c in counts]

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerow(row)


def write_events_csv(path: Path, events: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["offset_sec", "phase", "function_id"])
        for ev in events:
            w.writerow([f"{ev['offset_sec']:.4f}", ev["phase"], ev["function_id"]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate bursty Azure-format invocation trace")
    parser.add_argument("--duration-min", type=int, default=5, help="Trace length in minutes (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument(
        "--idle-gap-sec",
        type=float,
        default=19.0,
        help="Quiet lull duration (> gateway idle-timeout to force scale-to-zero, default: 19s)",
    )
    parser.add_argument("--out-prefix", type=str, default=None, help="Output filename prefix inside benchmark/traces/")
    args = parser.parse_args()

    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix or f"azure_bursty_{args.duration_min}min"

    events, phases = build_schedule(args.duration_min, args.seed, args.idle_gap_sec)

    azure_csv = TRACES_DIR / f"{prefix}.csv"
    events_csv = TRACES_DIR / f"{prefix}_events.csv"
    phases_json = TRACES_DIR / f"{prefix}_phases.json"

    write_azure_minute_csv(azure_csv, events, args.duration_min)
    write_events_csv(events_csv, events)
    phases_json.write_text(
        json.dumps(
            {
                "duration_min": args.duration_min,
                "seed": args.seed,
                "idle_gap_sec": args.idle_gap_sec,
                "total_requests": len(events),
                "phases": phases,
            },
            indent=2,
        )
    )

    n_burst = sum(1 for e in events if e["phase"] == "bursty")
    n_steady = sum(1 for e in events if e["phase"] == "steady")
    print(f"✅ Generated {args.duration_min}-minute Azure-format bursty trace (seed={args.seed})")
    print(f"   Total requests : {len(events)}  (steady={n_steady}, bursty={n_burst})")
    print(f"   Azure CSV      : {azure_csv}")
    print(f"   Replay events  : {events_csv}")
    print(f"   Phase metadata : {phases_json}")


if __name__ == "__main__":
    main()
