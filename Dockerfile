# syntax=docker/dockerfile:1.4
# --- Build stage ---
FROM rust:1.93-slim AS builder

RUN apt-get update && \
    apt-get install -y --no-install-recommends pkg-config libssl-dev curl && \
    rm -rf /var/lib/apt/lists/*

# sccache 0.10: content-addressed compiler cache. Adds value over target/ mount alone
# in three scenarios: (1) target/ pruned between builds, (2) parallel branches sharing
# dep code, (3) comment-only source changes that change target/ layer hash but not
# compiled object content. Paths inside docker are stable (/app) so no --remap-path-prefix
# needed — cache keys are deterministic and hit rate is high.
# Download aarch64 or x86_64 musl binary based on build host architecture.
ENV SCCACHE_VERSION=0.15.0
RUN ARCH=$(uname -m) && \
    curl -fsSL "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/sccache-v${SCCACHE_VERSION}-${ARCH}-unknown-linux-musl.tar.gz" \
    | tar xz --strip-components=1 -C /usr/local/bin "sccache-v${SCCACHE_VERSION}-${ARCH}-unknown-linux-musl/sccache" && \
    chmod +x /usr/local/bin/sccache

ENV RUSTC_WRAPPER=/usr/local/bin/sccache
ENV SCCACHE_DIR=/root/.cache/sccache
# sccache does not cache incremental build artifacts; disabling avoids wasted work
# writing incremental state that sccache will never read.
ENV CARGO_INCREMENTAL=0

WORKDIR /app

# Layer 1: dep-only build (cached until Cargo.toml / Cargo.lock changes).
# Pre-compiles all crates.io dependencies against a stub binary so that
# source-code changes don't invalidate this layer.
COPY Cargo.toml Cargo.lock ./
# Stubs for all three Cargo targets so the dep-only layer compiles:
# - src/main.rs       — [[bin]] embed-server (default; implicit pre-Phase-2)
# - src/bin/worker.rs — [[bin]] embed-worker (added Wave 1.2)
# - src/lib.rs        — [lib]  embed_server (added Wave 1.2)
RUN mkdir -p src/bin && \
    echo "fn main() {}" > src/main.rs && \
    echo "fn main() {}" > src/bin/worker.rs && \
    : > src/lib.rs
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/app/target,sharing=locked \
    --mount=type=cache,target=/root/.cache/sccache,sharing=locked \
    cargo build --release --locked --bins && \
    rm -rf src

# Layer 2: real source. Rebuilds only the embed-server crate on code changes.
# Build BOTH binaries (embed-server supervisor + embed-worker child process).
# Binaries must be copied OUT of the cache-mounted target/ dir before the
# RUN ends, or the layer loses them.
COPY src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/app/target,sharing=locked \
    --mount=type=cache,target=/root/.cache/sccache,sharing=locked \
    touch src/main.rs src/bin/worker.rs src/lib.rs && \
    cargo build --release --locked --bins && \
    mkdir -p /binaries && \
    cp target/release/embed-server /binaries/embed-server && \
    cp target/release/embed-worker /binaries/embed-worker && \
    sccache --show-stats || true

# --- Runtime stage ---
FROM debian:trixie-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

# ONNX Runtime 1.24.3 shared library, taken from the PyPI manylinux wheel:
# github.com/microsoft/onnxruntime releases are no longer reachable (404). The wheel
# ships the same libonnxruntime.so as the release tarball, as capi/libonnxruntime.so.<ver>.
# URL + sha256 are pinned per arch (https://pypi.org/pypi/onnxruntime/1.24.3/json).
ARG TARGETARCH
RUN ORT_VER="1.24.3" && \
    if [ "$TARGETARCH" = "arm64" ]; then \
      ORT_WHL="1c/dc/1f5489f7b21817d4ad352bf7a92a252bd5b438bcbaa7ad20ea50814edc79/onnxruntime-${ORT_VER}-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl"; \
      ORT_SHA="0a9847b870b6cb462652b547bc98c49e0efb67553410a082fde1918a38707452"; \
    else \
      ORT_WHL="28/7c/fd253da53594ab8efbefdc85b3638620ab1a6aab6eb7028a513c853559ce/onnxruntime-${ORT_VER}-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"; \
      ORT_SHA="b354afce3333f2859c7e8706d84b6c552beac39233bcd3141ce7ab77b4cabb5d"; \
    fi && \
    apt-get update && apt-get install -y --no-install-recommends unzip && \
    curl -fsSL -o /tmp/ort.whl "https://files.pythonhosted.org/packages/${ORT_WHL}" && \
    echo "${ORT_SHA}  /tmp/ort.whl" | sha256sum -c - && \
    unzip -p /tmp/ort.whl "onnxruntime/capi/libonnxruntime.so.${ORT_VER}" > /usr/lib/libonnxruntime.so && \
    chmod 0755 /usr/lib/libonnxruntime.so && \
    ldconfig && \
    rm -f /tmp/ort.whl && \
    apt-get purge -y --auto-remove unzip && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /binaries/embed-server /usr/local/bin/embed-server
COPY --from=builder /binaries/embed-worker /usr/local/bin/embed-worker

ENV ORT_DYLIB_PATH=/usr/lib/libonnxruntime.so
# Default location for spawned worker processes. Compose can override via
# EMBED_WORKER_BIN / EMBED_WORKER_SOCKET_DIR when EMBED_MULTI_PROCESS=1.
ENV EMBED_WORKER_BIN=/usr/local/bin/embed-worker
ENV EMBED_WORKER_SOCKET_DIR=/tmp/embed-workers

EXPOSE 8082

ENTRYPOINT ["embed-server"]
