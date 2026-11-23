# ============================================================================
#  oci-worker/Dockerfile
#  Multi-stage build → slim Alpine ARM64 image (~30MB compressed).
#
#  Build:
#    docker build --platform linux/arm64 -t oci-worker:latest \
#           -f workers/oci-worker/Dockerfile .
#  Run (smoke-test):
#    echo '{"mock":true}' | \
#      docker run --rm -i \
#        -v "$(pwd)/models:/models:ro" \
#        oci-worker:latest
# ============================================================================

# ── Stage 1: Compile the Rust binary inside a Rust/Alpine builder ──────────
FROM --platform=linux/arm64 rust:alpine AS builder

# musl-dev is required for static linking on Alpine.
RUN apk add --no-cache musl-dev

WORKDIR /build

# Copy only manifests first so dependency layers are cached across source changes.
COPY workers/oci-worker/Cargo.toml ./Cargo.toml
COPY workers/oci-worker/build.rs   ./build.rs

# Create a dummy main so `cargo build` can resolve all deps without real source.
RUN mkdir -p src && echo 'fn main(){}' > src/main.rs
RUN cargo update
RUN cargo build --release 2>/dev/null || true
RUN rm -f src/main.rs

# Now copy real source and build for real.
COPY workers/oci-worker/src ./src
# Touch build.rs to force regeneration of imagenet_labels.rs
RUN touch build.rs src/main.rs
RUN cargo build --release

# ── Stage 2: Minimal runtime image ────────────────────────────────────────
FROM --platform=linux/arm64 alpine:3.21 AS runtime

# No extra packages needed – static musl binary is fully self-contained.
COPY --from=builder /build/target/release/oci-worker /usr/local/bin/oci-worker

# /models is a mount-point; the host project's ./models/ dir is bind-mounted.
RUN mkdir /models

# The worker reads /models/mobilenetv2-int8.onnx at startup.
# Mount with:  -v $(pwd)/models:/models:ro
ENTRYPOINT ["/usr/local/bin/oci-worker"]
