#!/usr/bin/env python3
"""
benchmark/load_generator.py
───────────────────────────
Pure-stdlib asyncio HTTP/1.1 trace-driven load generator.
Replays either:
  1. A sub-second event schedule CSV (`offset_sec,phase,function_id`) generated
     by generate_trace.py (recommended for paired experiments across modes), OR
  2. An official Microsoft Azure Functions per-minute CSV
     (`HashOwner,HashApp,HashFunction,Trigger,1,2,...`), converting each
     minute's invocation count into bursty/Poisson arrivals.

Zero external Python dependencies required (works on stock Python 3.9–3.14).

Usage:
    python3 benchmark/load_generator.py \
        --trace benchmark/traces/azure_bursty_5min_events.csv \
        --url http://127.0.0.1:8080 \
        --payload-mode mock \
        --summary-out benchmark/results/hybrid_summary.json
"""

import argparse
import asyncio
import csv
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TENSOR_JSON = PROJECT_ROOT / "models/smoke_test_input.json"


def load_events_csv(path: Path, time_scale: float) -> list[tuple[float, str]]:
    events: list[tuple[float, str]] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            events.append((float(row["offset_sec"]) * time_scale, row.get("phase", "unknown")))
    events.sort(key=lambda x: x[0])
    return events


def load_azure_minute_csv(
    path: Path,
    minutes: int,
    row_index: int,
    max_per_min: int,
    seed: int,
    time_scale: float,
) -> list[tuple[float, str]]:
    """
    Parse an official Azure Functions `invocations_per_function_md.anon.d*.csv`
    slice and expand per-minute counts into sub-second arrival timestamps.
    """
    rng = random.Random(seed)
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    if row_index >= len(rows):
        raise ValueError(f"row_index={row_index} out of range (file has {len(rows)} rows)")

    row = rows[row_index]
    # Columns 4..end are minute 1..N invocation counts
    raw_counts = [int(float(x)) for x in row[4 : 4 + minutes]]
    peak = max(raw_counts) if raw_counts else 1
    scale = min(1.0, max_per_min / peak) if peak > max_per_min else 1.0
    median_cnt = statistics.median(raw_counts) if raw_counts else 0

    events: list[tuple[float, str]] = []
    for m_idx, raw_c in enumerate(raw_counts):
        c = max(0, int(round(raw_c * scale)))
        if c == 0:
            continue
        is_burst_min = raw_c > max(median_cnt * 1.5, 1)
        phase = "bursty" if is_burst_min else "steady"
        base_sec = m_idx * 60.0
        if is_burst_min:
            # Concentrate burst arrivals in a short spike window inside the minute
            span = min(10.0, max(2.0, c * 0.2))
            for _ in range(c):
                events.append(((base_sec + rng.uniform(0.0, span)) * time_scale, phase))
        else:
            for _ in range(c):
                events.append(((base_sec + rng.uniform(0.0, 59.5)) * time_scale, phase))

    events.sort(key=lambda x: x[0])
    return events


async def post_infer_http(
    host: str,
    port: int,
    path: str,
    payload: bytes,
    timeout: float,
) -> tuple[int, float, dict | None, str | None]:
    """Lightweight async HTTP/1.1 POST using pure asyncio streams."""
    t0 = time.perf_counter()
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
    except Exception as exc:
        return 0, (time.perf_counter() - t0) * 1000.0, None, f"connect error: {exc}"

    try:
        req_head = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("ascii")

        writer.write(req_head)
        writer.write(payload)
        await asyncio.wait_for(writer.drain(), timeout=timeout)

        raw = await asyncio.wait_for(reader.read(), timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        sep = raw.find(b"\r\n\r\n")
        if sep == -1:
            return 0, elapsed_ms, None, "malformed HTTP response"

        header_lines = raw[:sep].decode("latin1").split("\r\n")
        status_code = int(header_lines[0].split(" ")[1])
        body = raw[sep + 4 :].strip()

        parsed = None
        if status_code == 200 and body:
            parsed = json.loads(body.decode("utf-8"))
            return status_code, elapsed_ms, parsed, None
        return status_code, elapsed_ms, None, body.decode("utf-8", errors="replace")[:200]
    except Exception as exc:
        return 0, (time.perf_counter() - t0) * 1000.0, None, str(exc)
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[int(k)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


async def run_replay(
    events: list[tuple[float, str]],
    url: str,
    payload: bytes,
    req_timeout: float,
    max_in_flight: int,
) -> dict:
    parsed_url = urlparse(url)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or 8080
    path = parsed_url.path.rstrip("/") + "/infer"

    sem = asyncio.Semaphore(max_in_flight)
    results: list[dict] = []
    start_wall = time.time()
    t0 = time.monotonic()

    async def dispatch(idx: int, offset_sec: float, phase: str) -> None:
        delay = (t0 + offset_sec) - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

        sent_offset = time.monotonic() - t0
        async with sem:
            status, client_ms, body, err = await post_infer_http(host, port, path, payload, req_timeout)

        done_offset = time.monotonic() - t0
        rec = {
            "seq": idx,
            "scheduled_sec": round(offset_sec, 4),
            "sent_sec": round(sent_offset, 4),
            "done_sec": round(done_offset, 4),
            "phase": phase,
            "status": status,
            "client_latency_ms": round(client_ms, 3),
            "error": err,
        }
        if body:
            rec["runtime_used"] = body.get("runtime_used")
            rec["is_cold_start"] = body.get("is_cold_start")
            rec["total_latency_ms"] = body.get("total_latency_ms")
            rec["inference_ms"] = body.get("inference_ms")
            rec["worker_rss_mb"] = body.get("worker_rss_mb")
            rec["mode"] = body.get("mode")
            rec["spike_detected"] = body.get("spike_detected")
        results.append(rec)

        if idx % 25 == 0 or idx == len(events):
            ok_so_far = sum(1 for r in results if r["status"] == 200)
            print(
                f"   [{done_offset:6.1f}s] progress {len(results):4d}/{len(events)}  "
                f"ok={ok_so_far}  last={rec.get('runtime_used', 'err')} "
                f"cold={rec.get('is_cold_start', '-')} lat={client_ms:6.1f}ms",
                flush=True,
            )

    tasks = [
        asyncio.create_task(dispatch(i, off, phase))
        for i, (off, phase) in enumerate(events, 1)
    ]
    await asyncio.gather(*tasks)
    elapsed_total = time.monotonic() - t0

    ok_recs = [r for r in results if r["status"] == 200]
    err_recs = [r for r in results if r["status"] != 200]
    lats = sorted(r["client_latency_ms"] for r in ok_recs)
    cold_lats = sorted(r["client_latency_ms"] for r in ok_recs if r.get("is_cold_start"))

    phase_stats = {}
    for ph in ("steady", "bursty"):
        ph_recs = [r for r in ok_recs if r["phase"] == ph]
        if ph_recs:
            ph_lats = sorted(r["client_latency_ms"] for r in ph_recs)
            # Active span of requests in this phase (excluding idle gaps)
            phase_stats[ph] = {
                "count": len(ph_recs),
                "p50_ms": round(percentile(ph_lats, 50), 2),
                "p95_ms": round(percentile(ph_lats, 95), 2),
                "p99_ms": round(percentile(ph_lats, 99), 2),
                "wasm_count": sum(1 for r in ph_recs if r.get("runtime_used") == "wasm"),
                "container_count": sum(1 for r in ph_recs if r.get("runtime_used") == "container"),
            }

    return {
        "start_epoch": start_wall,
        "elapsed_sec": round(elapsed_total, 3),
        "total_sent": len(results),
        "ok_count": len(ok_recs),
        "error_count": len(err_recs),
        "overall_rps": round(len(ok_recs) / max(elapsed_total, 1e-6), 3),
        "p50_ms": round(percentile(lats, 50), 2),
        "p95_ms": round(percentile(lats, 95), 2),
        "p99_ms": round(percentile(lats, 99), 2),
        "cold_count": len(cold_lats),
        "cold_p50_ms": round(percentile(cold_lats, 50), 2),
        "cold_p99_ms": round(percentile(cold_lats, 99), 2),
        "wasm_count": sum(1 for r in ok_recs if r.get("runtime_used") == "wasm"),
        "container_count": sum(1 for r in ok_recs if r.get("runtime_used") == "container"),
        "phase_stats": phase_stats,
        "records": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace-driven asyncio load generator for ML placement gateway")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", type=Path, help="Sub-second events CSV (from generate_trace.py)")
    src.add_argument("--azure-csv", type=Path, help="Official Azure Functions per-minute invocations CSV")

    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Gateway base URL")
    parser.add_argument("--payload-mode", choices=["mock", "tensor"], default="mock")
    parser.add_argument("--tensor-file", type=Path, default=DEFAULT_TENSOR_JSON)
    parser.add_argument("--time-scale", type=float, default=1.0, help="Replay time multiplier (<1 speeds up)")
    parser.add_argument("--minutes", type=int, default=5, help="Minutes to slice when using --azure-csv")
    parser.add_argument("--row", type=int, default=0, help="Function row index when using --azure-csv")
    parser.add_argument("--max-per-min", type=int, default=180, help="Cap invocations/min when scaling --azure-csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--req-timeout", type=float, default=65.0)
    parser.add_argument("--max-in-flight", type=int, default=24)
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    if args.trace:
        events = load_events_csv(args.trace, args.time_scale)
    else:
        events = load_azure_minute_csv(
            args.azure_csv, args.minutes, args.row, args.max_per_min, args.seed, args.time_scale
        )

    if not events:
        print("❌ Trace contains 0 events.", file=sys.stderr)
        sys.exit(1)

    if args.payload_mode == "mock":
        payload = b'{"mock":true}'
    else:
        if not args.tensor_file.exists():
            print(f"❌ Tensor file not found: {args.tensor_file}", file=sys.stderr)
            sys.exit(1)
        payload = args.tensor_file.read_bytes().strip()

    span = events[-1][0]
    print(f"▶  Replaying {len(events)} requests over {span:.1f}s against {args.url} (payload={args.payload_mode})")
    summary = asyncio.run(run_replay(events, args.url, payload, args.req_timeout, args.max_in_flight))

    print("\n── Replay Summary ───────────────────────────────────────")
    print(f"   Completed : {summary['ok_count']}/{summary['total_sent']}  (errors={summary['error_count']})")
    print(f"   Elapsed   : {summary['elapsed_sec']:.1f}s  ({summary['overall_rps']:.2f} req/s overall)")
    print(f"   Latency   : p50={summary['p50_ms']:.1f}ms  p95={summary['p95_ms']:.1f}ms  p99={summary['p99_ms']:.1f}ms")
    print(f"   ColdStart : n={summary['cold_count']}  p50={summary['cold_p50_ms']:.1f}ms  p99={summary['cold_p99_ms']:.1f}ms")
    print(f"   Runtimes  : wasm={summary['wasm_count']}  container={summary['container_count']}")

    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2))
        print(f"   Saved     : {args.summary_out}")


if __name__ == "__main__":
    main()
