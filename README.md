English | [简体中文](README.zh-CN.md)

# prism-infer

A local LLM inference engine and desktop app written in Rust. Single binary (`prism`), single config file (`engine.toml`), no database or external services required.

`prism-infer` is currently at **`0.1.0`**. You can run models directly from the terminal, expose OpenAI- and Anthropic-compatible HTTP APIs, or use the built-in Studio UI (embedded in `/dashboard` or packaged as a native desktop app).

## Download & Run

Each release includes both a native desktop installer and a standalone CLI archive (see [docs/guides/portable.md](docs/guides/portable.md) for details and checksum verification):

**Desktop app (`prism-infer-gui-*`)**
- **macOS (Apple Silicon, macOS 13+)**: `.dmg` (built-in Metal and CPU backends). Builds are unsigned; if Gatekeeper blocks the first launch after copying to `/Applications`, run:
  ```sh
  xattr -dr com.apple.quarantine "/Applications/Prism Infer.app"
  ```
- **Windows (x64)**: `-setup.exe` (bundles `cuda13`, `cuda12`, and `vulkan` plugins).
- **Linux (x64 / arm64, `glibc <= 2.35`)**: `.AppImage` and `.deb` (x64 bundles `cuda13`, `cuda12`, and `vulkan`; arm64 bundles `vulkan`).

**CLI / Server (`prism-infer-cli-*`)**

Extract the archive and run `prism` (`prism.exe` on Windows) directly—there are no wrapper scripts. On macOS, run `xattr -dr com.apple.quarantine .` inside the extracted folder if blocked.

```sh
# Check detected drivers and available backends
./prism doctor

# Start the local HTTP server + embedded Web Studio at http://127.0.0.1:18100/dashboard
./prism serve --config engine.toml

# Or run a local model directly in the terminal
./prism run ./Qwen3.5-4B-Q4_K_M.gguf "Explain KV cache in one sentence" --no-think
./prism chat ./Qwen3.5-4B-Q4_K_M.gguf
```

## Supported Hardware

| Backend | Status (`0.1.0`) | Notes |
| :--- | :--- | :--- |
| **Apple Silicon (Metal)** | Supported | Built-in. Uses Metal 4 where available with Metal 3 fallback on M1–M4; supports GGUF, Safetensors, FP8/NVFP4, MoE (up to 1024E) with Over-Memory Tiered MoE async lookahead prefetching, GDN, Gemma 4, Qwen4 (HC/GDN/PLE/QSA + batched prefill), Phase 2 Continuous Varlen Batching (up to 64 seqs, CoW PagedKV, Tiled FA2/Split-K), and Resident GPU Bidirectional Encoder. |
| **NVIDIA CUDA** | Supported | Dynamic plugins (`cuda13` for R580+ / CUDA 13+, `cuda12` for CUDA 12.x, plus legacy fallback), selected automatically from the host driver. Covers `sm_75` through `sm_120a` including Qwen4 QSA/batched prefill, >256E Over-Memory Tiered MoE with async lookahead prefetching, Phase 2 Continuous Varlen Batching (up to 64 seqs, CoW PagedKV, Tiled FA2/Split-K), and Resident GPU Bidirectional Encoder; no host CUDA Toolkit install needed. |
| **Vulkan** | Practical / Beta | Dynamic plugin with no Vulkan SDK dependency. Fine-grained per-model locks, optional FP16/INT8 KV cache, and dense models (including attention bias); MoE/GDN/PLE/QSA fall back to CPU. |
| **CPU** | Supported | Built-in with runtime SIMD dispatch (`AVX-512 VNNI`, `AVX2`, `ARM64 NEON`). |
| **ROCm / Ascend / NPU** | Planned | Config enum reserved; no runtime plugins yet. |
| **Multi-GPU Parallelism** | Planned | Current release targets single-GPU + RAM/NVMe tiering with Phase 2 Continuous Varlen Batching (up to 64 concurrent seqs, CoW PagedKV, Tiled FA2/Split-K), Resident GPU Bidirectional Encoder, and Over-Memory Tiered MoE async lookahead prefetching; multi-GPU tensor/pipeline parallelism is planned. |

## Benchmarks

Measured end-to-end on real hardware with GGUF models (`max_tokens=128`, pure decode `tok/s`; `vLLM` / `SGLang` run AWQ MARLIN on WSL2; `vllm-mlx` runs native MLX 4-bit on macOS).

### NVIDIA RTX 5080 16 GB (Windows CUDA 13.5 & WSL2 Linux CUDA 13.0)

| Workload | `prism-infer` (Win CUDA) | `prism-infer` (WSL2 Linux) | `llama.cpp` (Win CUDA) | `vLLM 0.35` (WSL2 AWQ) | `SGLang 1.0` (WSL2 AWQ) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-4B` `c=1`** | **`193.8 tok/s`** (`36.4ms` TTFT) | **`189.9 tok/s`** | `151.3` (`27.1ms`) | `186.1` (`22.5ms`) | `179.8` |
| **`Qwen3.5-4B` `c=4`** | **`534.1 tok/s`** | `438.4 tok/s` | `509.6` | `691.2` | `663.0` |
| **`Qwen3.5-4B` `c=16`** | **`1,061.8 tok/s`** | `720.2` (`735.5`*) | — | `2,251.0` | `818.7` |
| **`gemma-4-E4B` `c=1`** | **`133.4 tok/s`** (`10.2ms` TTFT) | **`140.3 tok/s`** (`21.9ms`) | `136.2` (`54.8ms`) | Failed to start | — |
| **`gemma-4-E4B` `c=32`** | **`1,257.3 tok/s`** (`57.9ms` TTFT) | `937.5` (`958.0`*) | `1,167.5` (`652.6ms`) | — | — |
| **`gemma-4-31B` Dense Offload (`c=1`)** | **`8.14–8.39 tok/s`** (load `16.7s`) | — | `7.84 tok/s` | `0.88 tok/s` (load `133.2s`) | — |
| **`Qwen4-35B-A3B` MoE Offload (`c=1`)** | **`16.71–17.58 tok/s`** (load `7.25s`) | — | `~10.3 tok/s` | Unsupported | — |
| **`bge-m3-Q8_0` `batch=32` / `c=8`** | **`1,216–1,712 texts/s`** / **`641.2 req/s`** | **`1,184.7 texts/s`** / **`584.2 req/s`** | `563.1 texts/s` / `295.0 req/s` | — | — |
| **`Qwen3-Embedding-0.6B` `batch=32`** | **`841.1 texts/s`** | — | `102.4 texts/s` | — | — |

*\* Non-greedy batched async sampling (`temperature=0.7, top_p=0.9`); `gemma-4-E4B` `c=32` on Native Windows reaches `1,167.7 tok/s` under `temperature=0.7`.*

### Apple M5 Pro (64 GB UMA · Metal 4)

| Workload | `prism-infer` (Metal 4 GGUF) | `vllm-mlx v0.6.0` (MLX 4-bit) | Notes |
| :--- | :---: | :---: | :--- |
| **`Qwen3.5-4B` `c=1`** | **`69.1–73.4 tok/s`** (`114ms` TTFT) | `72.3 tok/s` (`355ms` TTFT) | Parity on decode, **3.1× lower TTFT** |
| **`Qwen3.5-4B` `c=4 / c=8 / c=16`** | `202.6 / 309.9 / 400.3 tok/s` | `258.2 / 454.6 / 747.0 tok/s` | Native MLX 4-bit leads at high batch |
| **`gemma-4-31B` `c=1 / c=4 / c=8`** | **`13.40 / 36.85 / 51.13 tok/s`** | `15.11 / 52.61 / —` | Adaptive In-Place Repack saves `16.76 GB` UMA |
| **`Qwen4-35B-A3B` `c=1 / c=4 / c=8`** | **`37.4 / 40.2 / 40.5 tok/s`** | Unsupported | 16-slot `q4_ple` Varlen batching |
| **`bge-m3-Q8_0` `batch=32` / `c=8`** | **`1,010.8 texts/s`** / **`531.0 req/s`** | Unsupported | Resident GPU Bidirectional Encoder + Tiled FA2 |

**Over-Memory 122B MoE Offload (`Qwen3.5-122B-A10B-Q4_K_M`, 72 GB weights on 64 GB UMA):**

| Engine | Model Load | `c=1` Decode | `c=4` Aggregate Decode | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`prism-infer` (`0.1.0`)** | **`8.31 s`** | **`6.41 tok/s`** | **`7.56 tok/s`** | `~22 GB` RSS, ABI V2 async lookahead prefetch |
| `llama.cpp b12977 (cpu_moe_cache)` | `175.6 s` | `1.95 tok/s` | — | `prism-infer` **3.29× faster**, **21.1× faster load** |
| `koboldcpp v1.126.2 (moecpu)` | `82.2 s` | `1.94 tok/s` | — | `prism-infer` **3.30× faster**, **9.9× faster load** |
| `ik_llama.cpp (ot_exps_cpu)` | `136.6 s` | `1.20 tok/s` | — | `prism-infer` **5.34× faster**, **16.4× faster load** |

## What It Includes

- **One binary for server and CLI**: `prism serve` runs the HTTP gateway; `run`, `chat`, `info`, `bench`, `embed`, `rerank`, `ps`, `load`, `unload`, `pull`, and `doctor` work directly from the terminal. Commands that take a model target run in-process when given a local model file path, or talk to a running `prism` daemon when given a model ID.
- **OpenAI & Anthropic endpoints**: `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/v1/files`, `/v1/batches`, and `/v1/messages` (streaming SSE, tool calling, structured outputs, multimodal).
- **Runtime model management**: Hot-load, hot-unload, declarative pool reconciliation, and `always` / `on_demand` residency (with optional idle unloading) via `/admin/v1/*`.
- **Scheduling & KV caching**: Priority and prefix-aware dispatch, Phase 2 Continuous Varlen Batching (up to 64 concurrent sequences on Metal/CUDA), CoW PagedKV with Tiled FA2/Split-K attention, chunked prefill, selectable KV cache precision (`int8` / `fp16` / `fp8`), and tiered VRAM / RAM / NVMe prefix caching.
- **Built-in Studio UI**: Minimal monochrome web UI (`/dashboard`) and Tauri 2 desktop app (`apps/desktop`) for model management, hardware status, and stateless chat testing.

## CLI Examples

```sh
# Single-shot inference and interactive chat
prism run ./models/Qwen3.5-4B-Q4_K_M.gguf "Explain KV cache in one sentence" --no-think
echo "Summarize this log" | prism run qwen3.5-4b --max-tokens 256
prism chat ./models/Qwen3.5-4B-Q4_K_M.gguf --think

# Diagnostics and live daemon control
prism doctor
prism status
prism ps
prism load qwen3.5-4b --path /models/Qwen3.5-4B-Q4_K_M.gguf --residency on_demand
prism unload qwen3.5-4b

# Inspection, benchmarks, embeddings, reranking
prism info ./models/Qwen3.5-4B-Q4_K_M.gguf
prism bench qwen3.5-4b --warmup 1 --runs 3 --max-tokens 128
prism embed bge-m3 "hello prism" --dimensions 512
prism rerank bge-reranker --query "rust inference" "doc a" "doc b" --top-n 2

# Download a model with SHA-256 verification (huggingface, hf-mirror, modelscope, offline)
HF_TOKEN=hf_xxx prism pull --source huggingface --repo Qwen/Qwen3-4B-GGUF \
  --file qwen3-4b-q4_k_m.gguf --out ./models --sha256 <EXPECTED_SHA256>
```

> **Remote admin access**: When `prism serve` binds outside loopback (e.g. `0.0.0.0:18100`), mutating and directory-scanning `/admin/v1/*` routes are blocked unless `[[enterprise.api_keys]]` includes an entry with `role = "admin"`. Pass `--host` and `--api-key` (or `PRISM_HOST` / `PRISM_API_KEY`) for remote administration. See [SECURITY.md](SECURITY.md).

## Building from Source

Requires Rust `1.99.1` (pinned in [rust-toolchain.toml](rust-toolchain.toml); MSRV `1.94.1`), Node.js `24+`, and `pnpm@11.3.0`.

```sh
# Start the server with the default localhost config (127.0.0.1:18100, no preloaded models)
cp config/engine.localhost.toml config/engine.toml
cargo run --locked -p prism-server --bin prism -- check-config --config config/engine.toml
cargo run --locked -p prism-server --bin prism -- serve --config config/engine.toml
```

To embed the Web Studio into the `prism` binary:

```sh
pnpm install --frozen-lockfile
pnpm openapi:sync
pnpm --filter @prism-infer/web build
cargo run --locked -p prism-server --bin prism --features embed-web-ui -- serve --config config/engine.localhost.toml
```

To run the Tauri desktop app in dev mode:

```sh
pnpm install --frozen-lockfile
pnpm dev:desktop
```

## Docker

Build `runtime-cpu`, `runtime-vulkan`, or `runtime-cuda` from [deploy/docker/Dockerfile](deploy/docker/Dockerfile), or use Compose:

```sh
# CPU (binds 127.0.0.1:18100)
docker compose -f deploy/docker/docker-compose.yml up -d --build

# NVIDIA GPU
docker compose -f deploy/docker/docker-compose.yml -f deploy/docker/docker-compose.gpu.yml up -d --build
```

See [docs/guides/docker.md](docs/guides/docker.md) for container flags, `PRISM_HAL_DIR`, and the [systemd unit](deploy/systemd/prism.service).

## Repository Layout

All Rust crates forbid `unsafe` code except `crates/hal`, which isolates native C/Metal/CUDA/Vulkan FFI behind ABI `210`.

| Path | Description |
| :--- | :--- |
| `crates/protocol` | Zero-IO DTOs, OpenAPI/JSON Schema types, and config models |
| `crates/hal` | Hardware abstraction layer, built-in CPU/Metal backends, and dynamic CUDA/Vulkan plugin loader |
| `crates/engine` | Model loaders (GGUF, Safetensors, `.prism`), placement solver, KV cache, scheduler, and execution graphs |
| `crates/server` | HTTP gateway, `prism` CLI, and optional embedded Web Studio |
| `apps/desktop` | Tauri 2 desktop shell |
| `apps/web` | React + TypeScript Studio frontend |
| `packages/sdk` | Generated TypeScript OpenAPI client (`@prism-infer/sdk`) |

## Common Scripts

| Command | Action |
| :--- | :--- |
| `pnpm dev:server` | Run `prism serve` with `config/engine.localhost.toml` |
| `pnpm dev:web` | Start Web Studio Vite dev server |
| `pnpm dev:desktop` | Start Vite (if needed) and launch the Tauri desktop shell |
| `pnpm build:desktop` | Build Web Studio and release `prism-desktop` |
| `pnpm openapi:sync` | Export OpenAPI schema and regenerate `packages/sdk` |
| `pnpm lint` | Run Biome, `cargo xtask check-arch`, and `cargo clippy --workspace --all-targets -- -D warnings` |
| `pnpm typecheck` | Type-check `apps/web` and `packages/sdk` |
| `pnpm test` | Run Rust (`cargo nextest`) and JS tests |
| `pnpm clean:cache` | Trim Cargo build cache (`cargo sweep --maxsize 15GB`) and pnpm store |

## Documentation & License

- [Docs Index](docs/README.md) · [Architecture](docs/architecture.md) · [Release Packages](docs/guides/portable.md)
- [Development](docs/guides/development.md) · [Docker](docs/guides/docker.md) · [HAL Plugins](docs/guides/hal-plugins.md)
- [Example Config](config/engine.example.toml) · [Docker Config](config/engine.docker.toml) · [Config Schema](config/schema/engine.schema.json)
- [Design Spec](DESIGN.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
- Licensed under [MIT](LICENSE). Third-party attributions are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
