#!/usr/bin/env python3
"""
scripts/fetch_azure_traces.py
─────────────────────────────
Downloads the official Microsoft Azure Functions 2019 Trace (Day 1 invocations CSV)
and extracts a real 15-function bursty/intermittent multi-model workload across
multiple random seeds (42, 101, 202) for Phase 2 (Points 4, 6, 7).

Output:
    benchmark/traces/azure_real_15fn_seed{42,101,202}.csv
    Columns: offset_sec,function_id,phase
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR   = PROJECT_ROOT / "benchmark/traces"
ARCHIVE_PATH = TRACES_DIR / "azurefunctions-dataset2019.tar.xz"
DAY1_CSV     = TRACES_DIR / "invocations_per_function_md.anon.d01.csv"
AZURE_URLS = [
    "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz",
    "https://azurecloudpublicdataset2.blob.core.windows.net/azurepublicdatasetv2/azurefunctions_dataset2019/azurefunctions-dataset2019.tar.xz",
]


def download_and_extract_day1() -> Path:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    if DAY1_CSV.exists():
        print(f">>> Azure Day 1 CSV already present: {DAY1_CSV}")
        return DAY1_CSV

    if not ARCHIVE_PATH.exists():
        downloaded = False
        for url in AZURE_URLS:
            print(f">>> Downloading official Azure Functions 2019 trace (~145 MB)...")
            print(f"    URL: {url}")
            res = subprocess.run(["curl", "-fL", "--progress-bar", "-o", str(ARCHIVE_PATH), url])
            if res.returncode == 0 and ARCHIVE_PATH.exists() and ARCHIVE_PATH.stat().st_size > 1_000_000:
                downloaded = True
                break
            ARCHIVE_PATH.unlink(missing_ok=True)
        if not downloaded:
            raise RuntimeError("Failed to download Azure Functions 2019 trace from all mirrors")
        print(f"    Downloaded {ARCHIVE_PATH.stat().st_size / (1024*1024):.1f} MB")

    print(">>> Extracting invocations_per_function_md.anon.d01.csv ...")
    subprocess.run(
        ["tar", "-xJf", str(ARCHIVE_PATH), "-C", str(TRACES_DIR), "invocations_per_function_md.anon.d01.csv"],
        check=True,
    )
    if not DAY1_CSV.exists():
        raise FileNotFoundError(f"Expected {DAY1_CSV} after extraction")
    return DAY1_CSV


def select_real_functions(
    day1_csv: Path,
    num_fns: int,
    start_min: int,
    window_mins: int,
    min_total: int = 80,
    max_total: int = 350,
) -> list[tuple[str, list[int]]]:
    """
    Scan Day 1 Azure CSV and select `num_fns` real HTTP-triggered functions
    with realistic intermittent/bursty activity in [start_min, start_min + window_mins):
      - active in at least 5 minutes and idle in at least 2 minutes (genuine burstiness)
      - total invocations in window between `min_total` and `max_total`
        so 15 functions produce ~2,000-3,000 real requests per run (Item 2).
    """
    selected: list[tuple[str, list[int]]] = []
    with day1_csv.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        col_start = 4 + start_min
        col_end = col_start + window_mins
        if col_end > len(header):
            raise ValueError("Requested window exceeds CSV columns")

        for row in reader:
            if len(row) < col_end:
                continue
            trigger = row[3].strip().lower()
            if trigger != "http":
                continue
            counts = [int(x) for x in row[col_start:col_end]]
            total = sum(counts)
            active_mins = sum(1 for c in counts if c > 0)
            idle_mins = window_mins - active_mins
            if min_total <= total <= max_total and active_mins >= 5 and idle_mins >= 2:
                fn_hash = row[2][:8]
                selected.append((fn_hash, counts))
                if len(selected) >= num_fns:
                    break

    if len(selected) < num_fns:
        raise RuntimeError(f"Only found {len(selected)} matching Azure functions (wanted {num_fns})")
    return selected


def build_event_schedule(
    functions: list[tuple[str, list[int]]],
    duration_sec: float,
    seed: int,
    max_events: int = 2200,
) -> list[tuple[float, str, str]]:
    """
    Disaggregate per-minute real Azure counts into sub-second arrival timestamps
    over `duration_sec`, preserving real burstiness (clustered bursts in high-count
    minutes, Poisson arrivals in low-count minutes).
    """
    rng = random.Random(seed)
    window_mins = len(functions[0][1])
    sec_per_min = duration_sec / float(window_mins)

    raw_events: list[tuple[float, str, str]] = []
    for idx, (_fn_hash, counts) in enumerate(functions):
        fn_id = f"fn-{idx:02d}"
        for m, cnt in enumerate(counts):
            if cnt <= 0:
                continue
            t_start = m * sec_per_min
            # High-count minutes (>=6 invocations) represent bursty phases;
            # cluster arrivals within a realistic sub-window of the minute.
            if cnt >= 6:
                burst_center = t_start + rng.uniform(0.15, 0.75) * sec_per_min
                burst_span = min(6.0, sec_per_min * 0.35)
                for _ in range(cnt):
                    t = burst_center + rng.uniform(-burst_span / 2, burst_span / 2)
                    t = max(t_start, min(t_start + sec_per_min - 0.05, t))
                    raw_events.append((t, fn_id, "bursty"))
            else:
                for _ in range(cnt):
                    t = t_start + rng.uniform(0.0, sec_per_min - 0.05)
                    raw_events.append((t, fn_id, "steady"))

    raw_events.sort(key=lambda x: x[0])
    # Downsample deterministically only if total exceeds max_events
    if len(raw_events) > max_events:
        indices = sorted(rng.sample(range(len(raw_events)), max_events))
        raw_events = [raw_events[i] for i in indices]
    return raw_events


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & slice real Azure Functions 2019 traces")
    parser.add_argument("--num-fns", type=int, default=15, help="Number of competing functions (default: 15)")
    parser.add_argument("--start-min", type=int, default=60, help="Start minute in Day 1 trace (default: 60)")
    parser.add_argument("--window-mins", type=int, default=30, help="Azure trace minutes to slice (default: 30)")
    parser.add_argument("--duration-sec", type=float, default=600.0, help="Replay duration in seconds (default: 600s = 10 min)")
    parser.add_argument("--max-events", type=int, default=2000, help="Target max requests per run (default: 2000)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404, 505, 606, 707, 808, 909])
    args = parser.parse_args()

    day1_csv = download_and_extract_day1()
    functions = select_real_functions(day1_csv, args.num_fns, args.start_min, args.window_mins)
    total_raw = sum(sum(c) for _, c in functions)
    print(f">>> Selected {len(functions)} real HTTP Azure functions (raw {args.window_mins}-min invocations = {total_raw}):")
    for idx, (h, c) in enumerate(functions[:5]):
        print(f"    fn-{idx:02d} (hash={h}): total={sum(c)}, active_mins={sum(1 for x in c if x>0)}/{len(c)}")
    print("    ...")

    for seed in args.seeds:
        events = build_event_schedule(functions, args.duration_sec, seed, max_events=args.max_events)
        out_path = TRACES_DIR / f"azure_real_{args.num_fns}fn_seed{seed}.csv"
        with out_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["offset_sec", "function_id", "phase"])
            for t, fn_id, phase in events:
                w.writerow([f"{t:.4f}", fn_id, phase])
        n_burst = sum(1 for _, _, p in events if p == "bursty")
        print(f"    Wrote {out_path.name}: {len(events)} requests ({n_burst} bursty, {len(events)-n_burst} steady, avg {len(events)/args.duration_sec:.2f} req/s)")


if __name__ == "__main__":
    main()
