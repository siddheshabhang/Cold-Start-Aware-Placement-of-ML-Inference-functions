# Cold-Start-Aware Placement of ML Inference Functions
## Across WebAssembly and OCI Container Runtimes on Resource-Constrained Linux Nodes

**M.Tech CSE Project Elective** — Native Linux (`x86_64` / `arm64`) evaluation of WebAssembly (Wasmtime, `.wasm` / precompiled `.cwasm`, `+simd128`) alongside low-level OCI containers (`crun` / `runc` via `containerd`) on the same Linux kernel with cgroups v2 and zero Kubernetes overhead.

---

## Project Structure

```text
Project/
├── models/                          # ONNX model weights (gitignored; downloaded via script)
│   ├── mobilenetv2-int8.onnx        # MobileNetV2 ONNX weights (~14.2 MB)
│   └── smoke_test_input.json        # Pre-encoded 1x3x224x224 float32 test tensor
│
├── workers/                         # Module 1: Identical Rust tract-onnx inference workers
│   ├── wasm-worker/                 # Rust → wasm32-wasip1 (Wasmtime, with/without +simd128 & .cwasm)
│   │   ├── Cargo.toml
│   │   ├── build.rs                 # Compile-time ImageNet-1000 label table
│   │   └── src/main.rs              # One-shot & persistent `--serve` NDJSON daemon
│   └── oci-worker/                  # Rust → static musl Linux binary packaged in OCI bundle
│       ├── Cargo.toml
│       ├── build.rs
│       ├── Dockerfile
│       └── src/main.rs
│
├── gateway/                         # Module 2: Pure-Go EWMA placement router & control plane
│   ├── go.mod
│   ├── main.go                      # CLI flags (--oci-runtime crun|runc|docker, --wasm-bin .wasm|.cwasm)
│   ├── ewma.go                      # Sliding-window + EWMA arrival-rate spike detector
│   ├── ewma_test.go                 # Unit tests
│   ├── worker.go                    # Warm pools, scale-to-zero reaper, Linux /proc RSS sampler
│   ├── router.go                    # all-wasm | all-container | hybrid placement policy
│   └── metrics.go                   # Thread-safe 7-column CSV metrics logger
│
├── benchmark/                       # Module 3: Trace-driven load generator & IEEE plotting suite
│   ├── generate_trace.py            # Synthetic bursty trace generator
│   ├── load_generator.py            # Pure-stdlib asyncio HTTP/1.1 trace replayer (--azure-csv, --payload-mode tensor)
│   ├── run_experiment.py            # Multi-mode orchestrator & summary table
│   └── plot_results.py              # Publication-ready IEEE plots (300 DPI PNG + PDF)
│
├── scripts/
│   ├── setup_vm.sh                  # Ubuntu 24.04 Linux VM bootstrap (crun, runc, containerd, Wasmtime, Rust, Go)
│   ├── build_linux_workers.sh       # Builds WASM (no-SIMD & +simd128, .wasm/.cwasm), musl OCI bundle, Go gateway
│   ├── benchmark_gate1.py           # Gate 1 validity suite (cold-start breakdown, +simd128, /proc RSS & PSS, 95% CIs)
│   ├── download_model.py            # Downloads MobileNetV2 ONNX & generates real smoke tensor
│   ├── validate_parity.py           # Verifies identical top-1 predictions across WASM & OCI (crun/runc)
│   └── test_gateway.py              # End-to-end smoke test for Module 2 gateway
│
└── README.md
```

---

## Quick Start (Native Linux — Ubuntu 24.04 LTS, cgroups v2)

### 1. Bootstrap VM & Dependencies
```bash
chmod +x scripts/setup_vm.sh
./scripts/setup_vm.sh
```

### 2. Build All Workers, OCI Bundles (`crun`/`runc`), and Gateway
```bash
chmod +x scripts/build_linux_workers.sh
./scripts/build_linux_workers.sh
```

### 3. Verify Parity & Run Gate 1 Validity Benchmarks
```bash
# Output parity check (real tensor payload, WASM vs crun OCI)
.venv/bin/python scripts/validate_parity.py --mode file --oci-runtime crun --oci-bundle oci-bundle/oneshot

# Gate 1: Cold-start breakdown (n=30) + Warm inference (+simd128 vs crun, n=50) + /proc RSS & PSS
sudo .venv/bin/python scripts/benchmark_gate1.py --cold-n 30 --warm-n 50
```

### 4. Run Gateway & Trace Benchmarks
```bash
# Start gateway with precompiled .cwasm and native crun OCI runtime
sudo ./gateway/gateway \
  --mode=hybrid \
  --oci-runtime=crun \
  --oci-bundle=./oci-bundle/serve \
  --wasm-bin=./workers/wasm-worker/wasm-worker-simd128.cwasm \
  --idle-timeout=15s
```

---

## Routing Modes & CSV Schema

| Mode | CLI Flag | Policy |
|------|----------|--------|
| All-WASM | `--mode=all-wasm` | Routes all requests to Wasmtime workers |
| All-Container | `--mode=all-container` | Routes all requests to native OCI (`crun`/`runc`) containers |
| Hybrid | `--mode=hybrid` | Absorbs spikes & cold starts via WASM; graduates steady warm traffic to OCI |

**Per-request CSV log schema:**
```text
timestamp,mode,runtime_used,is_cold_start,total_latency_ms,inference_latency_ms,worker_rss_mb
```
