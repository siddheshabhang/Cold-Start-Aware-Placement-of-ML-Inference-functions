#!/usr/bin/env bash
# ============================================================================
#  setup_vm.sh — Bootstrap Ubuntu 24.04 x86_64/arm64 Linux VM for Gate 1+
#  Installs: crun, runc, containerd, Wasmtime, Rust (+wasm32-wasip1, musl),
#            Go, Python venv, and clones the project repo.
# ============================================================================
set -euo pipefail

ARCH=$(uname -m)
echo ">>> Detected architecture: ${ARCH}"

echo ">>> [1/6] Installing system packages (crun, runc, containerd, build tools)..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
    build-essential pkg-config libssl-dev musl-tools \
    git curl wget jq tmux htop ca-certificates \
    python3 python3-venv python3-pip \
    crun runc containerd

# Ensure containerd service is running
sudo systemctl enable --now containerd

echo ">>> [2/6] Installing Rust + targets (wasm32-wasip1, musl)..."
if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi
# shellcheck disable=SC1091
source "$HOME/.cargo/env"
rustup target add wasm32-wasip1
if [ "$ARCH" = "x86_64" ]; then
    rustup target add x86_64-unknown-linux-musl
elif [ "$ARCH" = "aarch64" ]; then
    rustup target add aarch64-unknown-linux-musl
fi

echo ">>> [3/6] Installing Go 1.23..."
GO_VER="1.23.6"
GO_ARCH="amd64"
[ "$ARCH" = "aarch64" ] && GO_ARCH="arm64"
if ! command -v go >/dev/null 2>&1 || ! go version | grep -q "go1.23"; then
    curl -fsSL "https://go.dev/dl/go${GO_VER}.linux-${GO_ARCH}.tar.gz" -o /tmp/go.tar.gz
    sudo rm -rf /usr/local/go
    sudo tar -C /usr/local -xzf /tmp/go.tar.gz
    rm -f /tmp/go.tar.gz
fi
export PATH="/usr/local/go/bin:$HOME/.cargo/bin:$HOME/.wasmtime/bin:$PATH"
if ! grep -q '/usr/local/go/bin' "$HOME/.bashrc"; then
    echo 'export PATH="/usr/local/go/bin:$HOME/.cargo/bin:$HOME/.wasmtime/bin:$PATH"' >> "$HOME/.bashrc"
fi

echo ">>> [4/6] Installing Wasmtime..."
if ! command -v wasmtime >/dev/null 2>&1; then
    curl https://wasmtime.dev/install.sh -sSf | bash
fi
export PATH="$HOME/.wasmtime/bin:$PATH"

echo ">>> [5/6] Cloning project repository..."
PROJECT_DIR="$HOME/wasm-vs-docker"
if [ ! -d "$PROJECT_DIR" ]; then
    git clone https://github.com/siddheshabhang/Cold-Start-Aware-Placement-of-ML-Inference-functions.git "$PROJECT_DIR"
else
    echo "    Repo already exists at $PROJECT_DIR (skipping clone)"
fi

echo ">>> [6/6] Setting up Python venv & downloading MobileNetV2 ONNX model..."
cd "$PROJECT_DIR"
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q numpy matplotlib scipy requests onnxruntime

if [ ! -f "models/mobilenetv2-int8.onnx" ]; then
    .venv/bin/python scripts/download_model.py || echo "    Note: download_model.py needs manual check"
fi

echo ""
echo "============================================================================"
echo "  VM Bootstrap Complete! Versions installed:"
echo "============================================================================"
echo "  crun:       $(crun --version | head -1)"
echo "  runc:       $(runc --version | head -1)"
echo "  containerd: $(containerd --version)"
echo "  wasmtime:   $(wasmtime --version)"
echo "  rustc:      $(rustc --version)"
echo "  go:         $(go version)"
echo "  python:     $(.venv/bin/python --version)"
echo "  repo:       $PROJECT_DIR"
echo "============================================================================"
