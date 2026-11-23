# Cold-Start-Aware Placement of ML Inference Functions
## Across WebAssembly and OCI Container Runtimes on ARM64

**M.Tech Elective Research Project**

---

## Project Structure

```
Project/
├── models/                          # ONNX model weights (not in git)
│   ├── mobilenetv2-int8.onnx        # ~14 MB MobileNetV2 FP32/INT8
│   └── smoke_test_input.json        # Pre-encoded synthetic test tensor
│
├── workers/
│   ├── wasm-worker/                 # Module 1A: Rust → wasm32-wasip1
│   │   ├── Cargo.toml
│   │   ├── build.rs                 # Generates ImageNet label table
│   │   └── src/main.rs
│   └── oci-worker/                  # Module 1B: Rust → Alpine ARM64
│       ├── Cargo.toml
│       ├── build.rs
│       ├── Dockerfile
│       └── src/main.rs
│
├── gateway/                         # Module 2: Go HTTP placement router
│   ├── main.go
│   ├── ewma.go
│   ├── router.go
│   └── go.mod
│
├── benchmark/                       # Module 3: Load gen + plotting
│   ├── load_generator.py
│   ├── plot_results.py
│   ├── traces/                      # Azure trace CSVs
│   └── results/                     # Output CSVs from gateway
│
├── scripts/
│   ├── download_model.py            # One-shot model downloader
│   └── validate_parity.py           # Cross-runtime output parity checker
│
└── README.md
```

---

## Quick Start (copy-paste sequence)

### Step 0 — Install Prerequisites

```bash
# 1. Rust toolchain
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# 2. WASM target for Rust
rustup target add wasm32-wasip1

# 3. WasmEdge (native macOS ARM64 — no Docker needed for WASM)
curl -sSf https://raw.githubusercontent.com/WasmEdge/WasmEdge/master/utils/install.sh \
  | bash -s -- --version 0.14.1
source "$HOME/.wasmedge/env"

# 4. OrbStack (lightweight Docker replacement, capped at 2.5 GB RAM)
brew install orbstack
# Launch OrbStack from Applications, then:
orb start

# 5. Python deps (plotting only, Module 3)
pip3 install matplotlib numpy pandas
```

### Step 1 — Download Model

```bash
cd ~/Desktop/WASM\ Vs\ Docker/Project
python3 scripts/download_model.py
```

### Step 2 — Build WASM Worker

```bash
cd workers/wasm-worker
cargo build --release --target wasm32-wasip1 2>&1 | tail -5
```

**Smoke-test (mock tensor):**
```bash
cd ~/Desktop/WASM\ Vs\ Docker/Project
echo '{"mock":true}' | \
  wasmedge --dir ./models:/models \
    workers/wasm-worker/target/wasm32-wasip1/release/wasm-worker.wasm
```

**Expected output:**
```json
{"class_id":281,"label":"tabby cat","confidence":0.123,"inference_ms":38.4}
```
*(class_id and confidence will vary for mock input — what matters is valid JSON)*

### Step 3 — Build OCI Worker

```bash
cd ~/Desktop/WASM\ Vs\ Docker/Project
docker build --platform linux/arm64 \
  -t oci-worker:latest \
  -f workers/oci-worker/Dockerfile .
```

**Smoke-test:**
```bash
echo '{"mock":true}' | \
  docker run --rm -i \
    --platform linux/arm64 \
    -v "$(pwd)/models:/models:ro" \
    oci-worker:latest
```

### Step 4 — Validate Output Parity

```bash
python3 scripts/validate_parity.py --mode mock
```

**Expected output:**
```
✅  class_id match: 281 (tabby cat)
✅  confidence match within 1e-4: Δ=0.00000000
✅  PARITY PASSED — both workers agree on top-1 class.
```

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    Load Generator                        │
│         (Azure trace replay / bursty Poisson)           │
└───────────────────────┬─────────────────────────────────┘
                        │ HTTP POST /infer
                        ▼
┌─────────────────────────────────────────────────────────┐
│              Placement Router (Go)                       │
│    EWMA spike detector → mode: hybrid/wasm/container    │
│    Scale-to-zero idle timeout simulation                 │
│    Logs → benchmark/results/metrics.csv                 │
└───────────┬──────────────────────────┬──────────────────┘
            │ spike / cold             │ steady / warm
            ▼                          ▼
┌───────────────────┐      ┌───────────────────────────┐
│   WasmEdge WASM   │      │  OCI Container (OrbStack) │
│  wasm-worker.wasm │      │  oci-worker (Alpine ARM64) │
│  ~5ms cold start  │      │  ~400ms cold start        │
│  ~20MB RSS        │      │  ~80MB RSS                │
└───────────────────┘      └───────────────────────────┘
```

---

## Runtime Routing Modes

| Mode | Flag | Behaviour |
|------|------|-----------|
| All-WASM | `--mode=all-wasm` | Every request → WasmEdge |
| All-Container | `--mode=all-container` | Every request → OCI |
| Hybrid (default) | `--mode=hybrid` | EWMA spike → WASM; steady → OCI |

---

## CSV Log Schema

`benchmark/results/metrics.csv`

```
timestamp,mode,runtime_used,is_cold_start,total_latency_ms,inference_latency_ms,worker_rss_mb
2024-01-15T10:00:00.123Z,hybrid,wasm,true,47.2,41.1,19.8
2024-01-15T10:00:00.891Z,hybrid,container,false,24.3,18.7,82.1
```
