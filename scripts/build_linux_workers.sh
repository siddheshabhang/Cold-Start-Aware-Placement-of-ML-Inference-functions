#!/usr/bin/env bash
# ============================================================================
#  build_linux_workers.sh — Build all Gate 1 workers & OCI bundles on Linux
#  Produces:
#    - WASM (no SIMD):  .wasm + precompiled .cwasm
#    - WASM (+simd128): .wasm + precompiled .cwasm
#    - OCI static musl binary + crun/runc OCI bundles (oci-bundle/{serve,oneshot})
#    - Go placement gateway binary (gateway/gateway)
# ============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="$(uname -m)"
MUSL_TARGET="${ARCH}-unknown-linux-musl"

echo ">>> Project dir : ${PROJECT_DIR}"
echo ">>> Host arch   : ${ARCH} (musl target: ${MUSL_TARGET})"

# 1. Build WASM worker WITHOUT SIMD128
echo ">>> [1/5] Building wasm-worker (no SIMD128)..."
cd "${PROJECT_DIR}/workers/wasm-worker"
RUSTFLAGS="" cargo build --release --target wasm32-wasip1
cp target/wasm32-wasip1/release/wasm-worker.wasm wasm-worker-nosimd.wasm
wasmtime compile wasm-worker-nosimd.wasm -o wasm-worker-nosimd.cwasm

# 2. Build WASM worker WITH +simd128
echo ">>> [2/5] Building wasm-worker (+simd128)..."
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-wasip1
cp target/wasm32-wasip1/release/wasm-worker.wasm wasm-worker-simd128.wasm
wasmtime compile wasm-worker-simd128.wasm -o wasm-worker-simd128.cwasm

# Keep default wasm-worker.wasm + .cwasm pointing to +simd128 build
cp wasm-worker-simd128.wasm target/wasm32-wasip1/release/wasm-worker.wasm
cp wasm-worker-simd128.cwasm target/wasm32-wasip1/release/wasm-worker.cwasm

# 3. Build static musl OCI workers (BOTH mimalloc and default musl allocator for Item 4)
echo ">>> [3/5] Building oci-worker (${MUSL_TARGET}: mimalloc + default musl)..."
cd "${PROJECT_DIR}/workers/oci-worker"
cargo build --release --target "${MUSL_TARGET}"
OCI_BIN_MIMALLOC="${PROJECT_DIR}/workers/oci-worker/target/${MUSL_TARGET}/release/oci-worker"
cp "${OCI_BIN_MIMALLOC}" "${PROJECT_DIR}/workers/oci-worker/oci-worker-mimalloc"

cargo build --release --no-default-features --target "${MUSL_TARGET}"
OCI_BIN_MUSL="${PROJECT_DIR}/workers/oci-worker/target/${MUSL_TARGET}/release/oci-worker"
cp "${OCI_BIN_MUSL}" "${PROJECT_DIR}/workers/oci-worker/oci-worker-musl"
OCI_BIN="${PROJECT_DIR}/workers/oci-worker/oci-worker-mimalloc"

# 4. Assemble minimal OCI bundle for crun / runc
echo ">>> [4/5] Assembling OCI bundle at ${PROJECT_DIR}/oci-bundle..."
BUNDLE_ROOT="${PROJECT_DIR}/oci-bundle"
rm -rf "${BUNDLE_ROOT}"
mkdir -p "${BUNDLE_ROOT}/rootfs/usr/local/bin" \
         "${BUNDLE_ROOT}/rootfs/models" \
         "${BUNDLE_ROOT}/rootfs/proc" \
         "${BUNDLE_ROOT}/rootfs/dev" \
         "${BUNDLE_ROOT}/rootfs/sys" \
         "${BUNDLE_ROOT}/rootfs/tmp" \
         "${BUNDLE_ROOT}/serve" \
         "${BUNDLE_ROOT}/oneshot"

cp "${PROJECT_DIR}/workers/oci-worker/oci-worker-mimalloc" "${BUNDLE_ROOT}/rootfs/usr/local/bin/oci-worker"
cp "${PROJECT_DIR}/workers/oci-worker/oci-worker-mimalloc" "${BUNDLE_ROOT}/rootfs/usr/local/bin/oci-worker-mimalloc"
cp "${PROJECT_DIR}/workers/oci-worker/oci-worker-musl"     "${BUNDLE_ROOT}/rootfs/usr/local/bin/oci-worker-musl"
chmod +x "${BUNDLE_ROOT}/rootfs/usr/local/bin/oci-worker"*

python3 - "${BUNDLE_ROOT}" "${PROJECT_DIR}/models" <<'PYEOF'
import json
import sys
from pathlib import Path

bundle_root = Path(sys.argv[1])
models_dir = sys.argv[2]

def make_spec(args: list[str]) -> dict:
    return {
        "ociVersion": "1.0.2",
        "process": {
            "terminal": False,
            "user": {"uid": 0, "gid": 0},
            "args": args,
            "env": [
                "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            ],
            "cwd": "/",
            "capabilities": {
                "bounding": [],
                "effective": [],
                "inheritable": [],
                "permitted": [],
                "ambient": [],
            },
            "noNewPrivileges": True,
        },
        "root": {
            "path": str(bundle_root / "rootfs"),
            "readonly": True,
        },
        "hostname": "oci-worker",
        "mounts": [
            {
                "destination": "/proc",
                "type": "proc",
                "source": "proc",
            },
            {
                "destination": "/dev",
                "type": "tmpfs",
                "source": "tmpfs",
                "options": ["nosuid", "strictatime", "mode=755", "size=65536k"],
            },
            {
                "destination": "/tmp",
                "type": "tmpfs",
                "source": "tmpfs",
                "options": ["nosuid", "nodev", "mode=1777", "size=65536k"],
            },
            {
                "destination": "/models",
                "type": "bind",
                "source": models_dir,
                "options": ["rbind", "ro"],
            },
        ],
        "linux": {
            "namespaces": [
                {"type": "pid"},
                {"type": "ipc"},
                {"type": "uts"},
                {"type": "mount"},
                {"type": "network"},
            ],
            "maskedPaths": [
                "/proc/kcore",
                "/proc/latency_stats",
                "/proc/timer_list",
                "/proc/sched_debug",
            ],
            "readonlyPaths": [
                "/proc/asound",
                "/proc/bus",
                "/proc/fs",
                "/proc/irq",
                "/proc/sys",
                "/proc/sysrq-trigger",
            ],
        },
    }

(bundle_root / "serve" / "config.json").write_text(
    json.dumps(make_spec(["/usr/local/bin/oci-worker", "--serve"]), indent=2) + "\n"
)
(bundle_root / "oneshot" / "config.json").write_text(
    json.dumps(make_spec(["/usr/local/bin/oci-worker"]), indent=2) + "\n"
)
PYEOF

# 5. Build Go placement gateway
echo ">>> [5/5] Building Go placement gateway..."
cd "${PROJECT_DIR}/gateway"
go test ./...
go build -o gateway .

echo ""
echo "============================================================================"
echo "  Linux Build Complete!"
echo "  WASM (no SIMD)  : $(du -h "${PROJECT_DIR}/workers/wasm-worker/wasm-worker-nosimd.wasm" | cut -f1) (.wasm) / $(du -h "${PROJECT_DIR}/workers/wasm-worker/wasm-worker-nosimd.cwasm" | cut -f1) (.cwasm)"
echo "  WASM (+simd128) : $(du -h "${PROJECT_DIR}/workers/wasm-worker/wasm-worker-simd128.wasm" | cut -f1) (.wasm) / $(du -h "${PROJECT_DIR}/workers/wasm-worker/wasm-worker-simd128.cwasm" | cut -f1) (.cwasm)"
echo "  OCI static bin  : $(du -h "${OCI_BIN}" | cut -f1)"
echo "  OCI bundles     : ${BUNDLE_ROOT}/serve  &  ${BUNDLE_ROOT}/oneshot"
echo "  Gateway binary  : ${PROJECT_DIR}/gateway/gateway"
echo "============================================================================"
