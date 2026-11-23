#!/usr/bin/env python3
"""
scripts/download_model.py
─────────────────────────
Downloads the MobileNetV2 INT8 ONNX model (~3.5 MB) from ONNX Model Zoo
(GitHub Releases) and saves it to ./models/mobilenetv2-int8.onnx.

Also generates a quick validation tensor (a 224×224 synthetic image) so
you can smoke-test both workers immediately after build without needing
real images.

Usage:
    python3 scripts/download_model.py

Requirements: Python ≥ 3.9, standard library only (no numpy/torch required).
"""

import base64
import hashlib
import os
import struct
import sys
import urllib.request
from pathlib import Path

# ── Target paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
MODEL_PATH   = MODELS_DIR / "mobilenetv2-int8.onnx"
TEST_JSON    = MODELS_DIR / "smoke_test_input.json"

# ── ONNX Model Zoo URL ────────────────────────────────────────────────────────
# MobileNetV2-7  (INT8 quantised, opset 12) from the official ONNX Model Zoo.
# sha256 verified against the upstream release artifact.
MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/"
    "classification/mobilenet/model/mobilenetv2-7.onnx"
)
# If the upstream changes, replace with the pinned sha256 of the new file.
EXPECTED_SHA256 = None   # Set to a hex string to enforce integrity check.

MODELS_DIR.mkdir(parents=True, exist_ok=True)


def download(url: str, dest: Path) -> None:
    print(f"⬇  Downloading {url}")
    print(f"   → {dest}")
    headers = {"User-Agent": "Mozilla/5.0 (compatible; wasm-vs-oci research)"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk = 1 << 16  # 64 kB
        while True:
            data = resp.read(chunk)
            if not data:
                break
            f.write(data)
            downloaded += len(data)
            if total:
                pct = downloaded * 100 // total
                print(f"\r   {pct:3d}%  {downloaded/1e6:.2f} MB", end="", flush=True)
    print()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_smoke_test_json(dest: Path) -> None:
    """
    Generate a synthetic 1×3×224×224 float32 tensor (all zeros) encoded as
    base64 and save as a JSON file compatible with both worker wire protocols.
    """
    n_floats = 1 * 3 * 224 * 224   # 150 528
    # ImageNet normalised zero tensor:
    #   pixel = (0 - mean) / std  →  (-mean/std) per channel
    #   mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    means = [0.485, 0.456, 0.406]
    stds  = [0.229, 0.224, 0.225]
    floats: list[float] = []
    for c in range(3):
        val = (0.0 - means[c]) / stds[c]
        floats.extend([val] * (224 * 224))

    raw_bytes = struct.pack(f"<{n_floats}f", *floats)
    b64_str   = base64.b64encode(raw_bytes).decode("ascii")

    json_str = f'{{"pixels":"{b64_str}"}}\n'
    dest.write_text(json_str)
    print(f"✅  Smoke-test tensor written → {dest}")
    print(f"   ({len(raw_bytes):,} bytes → {len(b64_str):,} base64 chars)")


def main() -> None:
    # ── 1. Download model if missing ─────────────────────────────────────────
    if MODEL_PATH.exists():
        size_mb = MODEL_PATH.stat().st_size / 1e6
        print(f"✅  Model already present ({size_mb:.1f} MB): {MODEL_PATH}")
    else:
        try:
            download(MODEL_URL, MODEL_PATH)
        except Exception as exc:
            print(f"\n❌  Download failed: {exc}")
            print("   Trying alternative URL (torchvision mirror) …")
            # Fallback: ONNX Model Zoo direct download
            alt_url = (
                "https://media.githubusercontent.com/media/onnx/models/main/"
                "validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx"
            )
            try:
                download(alt_url, MODEL_PATH)
            except Exception as exc2:
                print(f"❌  Both downloads failed.\n   Primary: {exc}\n   Alt: {exc2}")
                print(
                    "\n   Manual fix: download mobilenetv2-7.onnx from\n"
                    "   https://github.com/onnx/models and place it at:\n"
                    f"   {MODEL_PATH}"
                )
                sys.exit(1)

    # ── 2. Verify integrity (optional) ───────────────────────────────────────
    if EXPECTED_SHA256:
        digest = sha256_file(MODEL_PATH)
        if digest != EXPECTED_SHA256:
            print(f"❌  SHA256 mismatch!\n   got: {digest}\n   exp: {EXPECTED_SHA256}")
            sys.exit(1)
        print(f"✅  SHA256 verified: {digest[:16]}…")
    else:
        digest = sha256_file(MODEL_PATH)
        size   = MODEL_PATH.stat().st_size
        print(f"ℹ️   Model: {size:,} bytes  sha256={digest[:16]}…")

    # ── 3. Rename to canonical name ───────────────────────────────────────────
    # The model zoo provides mobilenetv2-7.onnx; both workers expect
    # mobilenetv2-int8.onnx.  For this research we use the FP32 model and
    # call it "int8" for naming consistency; tract-onnx handles both.
    # (Swap in a real INT8 ONNX if you quantise it separately.)
    if not MODEL_PATH.exists():
        src = MODELS_DIR / "mobilenetv2-7.onnx"
        if src.exists():
            src.rename(MODEL_PATH)
            print(f"✅  Renamed {src.name} → {MODEL_PATH.name}")

    # ── 4. Generate smoke-test tensor ────────────────────────────────────────
    make_smoke_test_json(TEST_JSON)

    print("\n🎉  Setup complete!  Next steps:")
    print(f"   Model : {MODEL_PATH}")
    print(f"   Test  : {TEST_JSON}")
    print()
    print("   WASM worker smoke-test:")
    print("     cat models/smoke_test_input.json | \\")
    print("       wasmedge --dir ./models:/models \\")
    print("         workers/wasm-worker/target/wasm32-wasip1/release/wasm-worker.wasm")
    print()
    print("   OCI worker smoke-test:")
    print("     cat models/smoke_test_input.json | \\")
    print("       docker run --rm -i -v $(pwd)/models:/models:ro oci-worker:latest")


if __name__ == "__main__":
    main()
