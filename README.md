English | [简体中文](README.zh-CN.md)

# prism-infer

A local LLM inference engine and desktop app written in Rust. Single binary (`prism`), single config file (`engine.toml`), no database or external services required.

`prism-infer` is currently at **`0.1.0-alpha2`** (pre-release). You can run models directly from the terminal, expose OpenAI- and Anthropic-compatible HTTP APIs, or use the built-in Studio UI (embedded in `/dashboard` or packaged as a native desktop app).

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

| Backend | Status (`0.1.0-alpha2`) | Notes |
| :--- | :--- | :--- |
| **Apple Silicon (Metal)** | Supported | Built-in. Uses Metal 4 where available with Metal 3 fallback on M1–M4; supports GGUF, Safetensors, FP8/NVFP4, MoE (up to 1024E), GDN, Gemma 4, and full Qwen4 (HC/GDN/PLE/QSA + batched prefill). |
| **NVIDIA CUDA** | Supported | Dynamic plugins (`cuda13` for R580+ / CUDA 13+, `cuda12` for CUDA 12.x, plus legacy fallback), selected automatically from the host driver. Covers `sm_75` through `sm_120a` including Qwen4 QSA/batched prefill and >256E MoE; no host CUDA Toolkit install needed. |
| **Vulkan** | Practical / Beta | Dynamic plugin with no Vulkan SDK dependency. Fine-grained per-model locks, optional FP16/INT8 KV cache, and dense models (including attention bias); MoE/GDN/PLE/QSA fall back to CPU. |
| **CPU** | Supported | Built-in with runtime SIMD dispatch (`AVX-512 VNNI`, `AVX2`, `ARM64 NEON`). |
| **ROCm / Ascend / NPU** | Planned | Config enum reserved; no runtime plugins yet. |
| **Multi-GPU / `B > 1` GPU batching** | Planned | Current release targets single-GPU + RAM/NVMe tiering and single-sequence active GPU decode (with multi-slot KV prefix switching). |

## What It Includes

- **One binary for server and CLI**: `prism serve` runs the HTTP gateway; `run`, `chat`, `info`, `bench`, `embed`, `rerank`, `ps`, `load`, `unload`, `pull`, and `doctor` work directly from the terminal. Commands that take a model target run in-process when given a local model file path, or talk to a running `prism` daemon when given a model ID.
- **OpenAI & Anthropic endpoints**: `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/v1/files`, `/v1/batches`, and `/v1/messages` (streaming SSE, tool calling, structured outputs, multimodal).
- **Runtime model management**: Hot-load, hot-unload, declarative pool reconciliation, and `always` / `on_demand` residency (with optional idle unloading) via `/admin/v1/*`.
- **Scheduling & KV caching**: Priority and prefix-aware dispatch, chunked prefill, selectable KV cache precision (`int8` / `fp16` / `fp8`), and tiered VRAM / RAM / NVMe prefix caching.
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

Requires Rust `1.99.1` (pinned in [rust-toolchain.toml](rust-toolchain.toml); MSRV `1.94.1`), Node.js `24+`, `pnpm@11.3.0`, and Python `3.11+` (stdlib only).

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
| `pnpm lint` | Run Biome, `scripts/check_arch.py`, and `cargo clippy --workspace --all-targets -- -D warnings` |
| `pnpm typecheck` | Type-check `apps/web` and `packages/sdk` |
| `pnpm test` | Run Rust (`cargo nextest`) and JS tests |
| `pnpm clean:cache` | Trim Cargo build cache (`cargo sweep --maxsize 15GB`) and pnpm store |

## Documentation & License

- [Docs Index](docs/README.md) · [Architecture](docs/architecture.md) · [Release Packages](docs/guides/portable.md)
- [Development](docs/guides/development.md) · [Docker](docs/guides/docker.md) · [HAL Plugins](docs/guides/hal-plugins.md)
- [Example Config](config/engine.example.toml) · [Docker Config](config/engine.docker.toml) · [Config Schema](config/schema/engine.schema.json)
- [Design Spec](DESIGN.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
- Licensed under [MIT](LICENSE). Third-party attributions are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
