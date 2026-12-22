ARG NODE_IMAGE=node:24-slim
ARG RUST_IMAGE=rust:1.99.1-slim-bookworm@sha256:f2c004e3d2d8b547e8cf7ffbc29205385f4e71d23e53e4e383065db5e9f822cd
ARG DEBIAN_RUNTIME_IMAGE=debian:bookworm-slim
ARG CUDA_DEVEL_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu22.04
ARG CUDA_PLUGIN_NAME=libprism_hal_cuda12.so

# -----------------------------------------------------------------------------
# Stage 1: Web Studio UI bundle (`apps/web/dist`)
# -----------------------------------------------------------------------------
FROM ${NODE_IMAGE} AS web-builder

ENV COREPACK_ENABLE_DOWNLOAD_PROMPT=0
RUN corepack enable

WORKDIR /workspace
COPY VERSION package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY apps/web/package.json apps/web/package.json
COPY packages/sdk/package.json packages/sdk/package.json
RUN pnpm install --frozen-lockfile

COPY apps/web apps/web
COPY packages/sdk packages/sdk
RUN pnpm --filter @prism-infer/web build

# -----------------------------------------------------------------------------
# Stage 2: Rust daemon (`prism`) & zero-SDK C11 Vulkan HAL plugin
# -----------------------------------------------------------------------------
FROM ${RUST_IMAGE} AS rust-builder

ARG EMBED_WEB_UI=true

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY Cargo.toml Cargo.lock VERSION ./
COPY README.md ./
COPY crates crates
COPY apps/desktop/Cargo.toml apps/desktop/build.rs apps/desktop/
COPY apps/desktop/src apps/desktop/src
COPY --from=web-builder /workspace/apps/web/dist ./apps/web/dist

RUN mkdir -p /out \
    && if [ "${EMBED_WEB_UI}" = "true" ]; then \
         cargo build --release --locked -p prism-server --bin prism --features embed-web-ui; \
       else \
         cargo build --release --locked -p prism-server --bin prism; \
       fi \
    && cp target/release/prism /out/prism \
    && cc -O3 -std=c11 -shared -fPIC -DPRISM_VULKAN_BUILD_PLUGIN=1 \
         -Icrates/hal/csrc \
         crates/hal/csrc/vulkan/prism_hal_vulkan.c \
         crates/hal/csrc/prism_exec_runtime.c \
         -ldl -lm -lpthread \
         -o /out/libprism_hal_vulkan.so

# -----------------------------------------------------------------------------
# Stage 3: Out-of-tree NVIDIA CUDA HAL plugin (`libprism_hal_cuda12.so` / `libprism_hal_cuda13.so`)
# -----------------------------------------------------------------------------
FROM ${CUDA_DEVEL_IMAGE} AS cuda-plugin-builder

ARG CUDA_ARCHS="75;80;86;89;90;120;120a"
ARG CUDA_PLUGIN_NAME

WORKDIR /workspace
COPY crates/hal/csrc crates/hal/csrc

RUN mkdir -p /out \
    && GENCODE_FLAGS="" \
    && LAST_ARCH="" \
    && OLD_IFS="${IFS}" \
    && IFS=';' \
    && for arch in ${CUDA_ARCHS}; do \
         [ -n "${arch}" ] || continue; \
         GENCODE_FLAGS="${GENCODE_FLAGS} -gencode arch=compute_${arch},code=sm_${arch}"; \
         LAST_ARCH="${arch}"; \
       done \
    && IFS="${OLD_IFS}" \
    && if [ -n "${LAST_ARCH}" ]; then \
         PTX_ARCH="${LAST_ARCH%a}"; \
         GENCODE_FLAGS="${GENCODE_FLAGS} -gencode arch=compute_${PTX_ARCH},code=compute_${PTX_ARCH}"; \
       fi \
    && nvcc -std=c++17 -O3 -shared --cudart static \
         -Xcompiler -fPIC \
         -Xcompiler "-include crates/hal/csrc/cuda/cuda_glibc_compat.h" \
         -Icrates/hal/csrc -Icrates/hal/csrc/cuda \
         ${GENCODE_FLAGS} \
         crates/hal/csrc/prism_hal_cuda_plugin.cu \
         -ldl -lpthread -o "/out/${CUDA_PLUGIN_NAME}"

# -----------------------------------------------------------------------------
# Runtime Target A: CPU
# -----------------------------------------------------------------------------
FROM ${DEBIAN_RUNTIME_IMAGE} AS runtime-cpu

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system prism \
    && useradd --system --gid prism --home-dir /var/cache/prism-infer --shell /usr/sbin/nologin prism \
    && mkdir -p /etc/prism-infer /models /var/cache/prism-infer /usr/lib/prism-infer/hal \
    && chown -R prism:prism /var/cache/prism-infer

COPY --from=rust-builder /out/prism /usr/local/bin/prism
COPY config/engine.docker.toml /etc/prism-infer/engine.toml

USER prism
EXPOSE 18100
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["curl", "-fsS", "http://127.0.0.1:18100/healthz"]
ENTRYPOINT ["prism"]
CMD ["serve", "--config", "/etc/prism-infer/engine.toml", "--tcp", "0.0.0.0:18100"]

# -----------------------------------------------------------------------------
# Runtime Target B: Vulkan (vendor-agnostic GPU fallback)
# -----------------------------------------------------------------------------
FROM ${DEBIAN_RUNTIME_IMAGE} AS runtime-vulkan

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libvulkan1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system prism \
    && useradd --system --gid prism --home-dir /var/cache/prism-infer --shell /usr/sbin/nologin prism \
    && mkdir -p /etc/prism-infer /models /var/cache/prism-infer /usr/lib/prism-infer/hal \
    && chown -R prism:prism /var/cache/prism-infer

ENV PRISM_HAL_DIR=/usr/lib/prism-infer/hal
COPY --from=rust-builder /out/prism /usr/local/bin/prism
COPY --from=rust-builder /out/libprism_hal_vulkan.so /usr/lib/prism-infer/hal/libprism_hal_vulkan.so
COPY config/engine.docker.toml /etc/prism-infer/engine.toml

USER prism
EXPOSE 18100
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["curl", "-fsS", "http://127.0.0.1:18100/healthz"]
ENTRYPOINT ["prism"]
CMD ["serve", "--config", "/etc/prism-infer/engine.toml", "--tcp", "0.0.0.0:18100"]

# -----------------------------------------------------------------------------
# Runtime Target C: NVIDIA CUDA
# -----------------------------------------------------------------------------
FROM ${CUDA_RUNTIME_IMAGE} AS runtime-cuda

ARG CUDA_PLUGIN_NAME

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system prism \
    && useradd --system --gid prism --home-dir /var/cache/prism-infer --shell /usr/sbin/nologin prism \
    && mkdir -p /etc/prism-infer /models /var/cache/prism-infer /usr/lib/prism-infer/hal \
    && chown -R prism:prism /var/cache/prism-infer

ENV PRISM_HAL_DIR=/usr/lib/prism-infer/hal
COPY --from=rust-builder /out/prism /usr/local/bin/prism
COPY --from=cuda-plugin-builder /out/${CUDA_PLUGIN_NAME} /usr/lib/prism-infer/hal/${CUDA_PLUGIN_NAME}
COPY config/engine.docker.toml /etc/prism-infer/engine.toml

USER prism
EXPOSE 18100
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["curl", "-fsS", "http://127.0.0.1:18100/healthz"]
ENTRYPOINT ["prism"]
CMD ["serve", "--config", "/etc/prism-infer/engine.toml", "--tcp", "0.0.0.0:18100"]
