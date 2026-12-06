#!/usr/bin/env python3
"""
workers/ort-worker/serve_ort.py
───────────────────────────────
Persistent `--serve` NDJSON MobileNetV2 worker using native C++ ONNX Runtime
(`onnxruntime`), designed to run inside a containerd+runc OCI container as the
production-engine container baseline (Item 5).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time

import numpy as np
import onnxruntime as ort


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--model", default="/models/mobilenetv2-int8.onnx")
    args = parser.parse_args()

    t_load = time.perf_counter()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    load_ms = (time.perf_counter() - t_load) * 1000.0

    if args.serve:
        print(json.dumps({"status": "ready", "load_ms": round(load_ms, 3)}), flush=True)

    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        req = json.loads(s)
        if req.get("mock"):
            tensor = np.full((1, 3, 224, 224), 0.5, dtype=np.float32)
        else:
            raw = base64.b64decode(req["pixels"])
            tensor = np.frombuffer(raw, dtype=np.float32).reshape(1, 3, 224, 224)

        t0 = time.perf_counter()
        out = sess.run(None, {in_name: tensor})[0].reshape(-1)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        best_idx = int(np.argmax(out))
        print(
            json.dumps({
                "class_id": best_idx,
                "confidence": round(float(out[best_idx]), 6),
                "inference_ms": round(infer_ms, 3),
            }),
            flush=True,
        )
        if not args.serve:
            break


if __name__ == "__main__":
    main()
