# Changelog

All notable changes to `prism-infer` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-22

First general-availability (`0.1.0`) open-source release of `prism-infer` (MIT License): a single-binary, zero-Python local LLM and embedding/rerank inference engine and desktop Studio written in Rust, supporting Apple Silicon (Metal 4 / Metal 3), NVIDIA CUDA (`cuda13` / `cuda12` dynamic plugins on Windows & Linux/WSL2), Vulkan, and runtime-dispatched CPU SIMD.

### Added

- **Phase 2 Continuous Varlen Batching & CoW PagedKV**:
  - Unified continuous variable-length batching up to 64 concurrent sequences across Metal and CUDA with copy-on-write (`CoW`) PagedKV prefix sharing, APC retained prefix reuse, and ABI `210` `block_size` validation.
  - Universal PLE (`Gemma-4 PLE` & `Qwen4 q4_ple`) and External Tiered MoE Varlen batching, plus CUDA QSA Varlen pure-decode kernels (`max_seq_toks == 1`) enabling `qsa + external_tiered_moe` batched execution.
  - Dual-backend varlen chunkwise GDN prefill and 16-slot GDN recurrent state management across Metal and CUDA.
- **Dual-Backend Attention, Weight Repack & Kernel Fusions**:
  - Dual-backend SRAM-tiled Bidirectional Encoder FlashAttention-2 (`enc_bidir_varlen_attn_fa2` on Metal, `ck_enc_bidir_varlen_fa2` WMMA on CUDA), Paged Varlen FA2, and GQA-grouped Split-K Flash-Decode.
  - **Apple Silicon (Metal 4 / Metal 3)**: Adaptive In-Place weight repack (`Q4_K`, `Q8_0`, `Q6_K` 4-row SOA, `Q5_K`, `Q4_0`) automatically avoiding UMA memory doubling on large models (saving `16.76 GB` UMA on `gemma-4-31B`), unlocked `B >= 17` & Metal 4 `matmul2d` (`BK=64`), 2D batched argmax/sampling with inline softcap (reducing `c=32` dispatches from 65 to 2), and fused small operators.
  - **NVIDIA CUDA**: In-Place weight repack (`Q4_K`, `Q8_0`, `Q6_K` lossless `m16n8k16`, `Q5_K`, `Q4_0`), INT8 TensorCore MMA (`dp4a`/`mma`), cuBLASLt TensorCore tied FP16 `lm_head`, zero-redundant-SMEM `float4` GDN pure-decode kernel, packed single-H2D metadata, and async batched non-greedy sampling (eliminating per-sequence `cudaStreamSynchronize` barriers).
  - Direct GGML VRAM embedding lookup (`embed_tokens`) and zero-F32 tied weight loading across Metal and CUDA.
- **Over-Memory / Over-VRAM Offload & Resident GPU Encoders**:
  - Backward-compatible ABI `210` `PrismExternalMoeProviderV2Desc` (`struct_size` guard + optional async prefetch with v1 fallback), explicit candidate prefetch (`DueParked` > `ReadAhead`), zero-sleep `Condvar` In-Flight Direct-IO coalescing, and sliding-window backoff/auto-recovery guard.
  - Dual-backend (Metal dual-`MTLCommandBuffer` & CUDA dual-stream) intra-layer `SharedExpert` / I-O overlap and cross-layer lightweight lookahead router (`nextExtMoeLayerIdx`) for over-memory MoE offload (72 GB `Qwen3.5-122B-A10B` on 64 GB UMA at `6.41 tok/s` `c=1` / `7.56 tok/s` `c=4`, `8.31 s` load; `Qwen4-35B-A3B` on 16 GB RTX 5080 at `16.71–17.58 tok/s`, `7.25 s` load).
  - CUDA ping-pong async DMA dense offload (`gemma-4-31B` on 16 GB RTX 5080 at `8.14–8.39 tok/s`), parallel GGUF loading, CUDA MoE WDDM VRAM guard, and Windows working-set trimming.
  - Resident GPU Bidirectional Encoder Graph and zero-wait embedding micro-batcher for `bge-m3` (`1,216–1,712 texts/s` on RTX 5080; `1,010.8 texts/s` on Apple M5 Pro) and `Qwen3-Embedding-0.6B` (`841.1 texts/s`).
- **Benchmarking, Verification & Release Tooling**:
  - Wave P0 `stress-bench` harness (`cargo xtask stress-bench`), Decode Floor ledger, expanded `cargo xtask verify-version` multi-manifest check (`VERSION`, `Cargo.toml`, root/SDK/web `package.json`, `spirv-gen/Cargo.toml`), synced OpenAPI TypeScript SDK (`packages/sdk/src/generated/schema.d.ts`), and refreshed `config/schema/engine.schema.json`.

### Fixed

- Resolved GDN AB-BA lock-order deadlock, varlen leader starvation, CoW prefix hit mismatches, Metal multi-model MPS concurrent encoding race (`g_enc_exec_mutex`), and Metal/CUDA encoder LayerNorm shared-memory reduction WAR race (`enc_tg_sum` / `enc_block_sum_256`).
- Generalized GDN/MoE/KV-slot-budget/embedding paths (removing model-specific sentinels, eliminating unused PagedKV/repack overhead on offload, freeing duplicate CPU `embed`/`lm_head` buffers, and honoring `PRISM_ALLOW_DEGRADED_OFFLOAD` in `serve`).
- Hardened Linux & WSL2 CUDA 13 compatibility (`-std=c++17`, `cuda_glibc_compat.h` for glibc 2.41+, `-lpthread`) uniformly across `scripts/build-linux-hal.sh`, `scripts/build-windows-hal.cmd`, `deploy/docker/Dockerfile`, and `.github/workflows/release.yml`.
- Eliminated all C/CUDA compiler UB and truncation warnings (`prism_hal_cpu_simd.h` loop-wrap UB, `ck_vec_add_f32` `-Wrestrict` UB, `cudaLaunchConfig_t` `-Wclass-memaccess`, CUDA/Vulkan `-Wformat-truncation`).

### Known Limitations (`0.1.0` Scope Boundaries)

- **Planned for `0.2.x`**: ROCm / Ascend / NPU runtime plugins, multi-GPU tensor/pipeline parallelism, `SubprocessShm` multi-process worker isolation, and standalone Audio TTS / ASR endpoints (multimodal audio input decoding via `symphonia` is included in `0.1.0`).
- **macOS Desktop signing**: Prebuilt macOS `.dmg` and CLI archives are currently ad-hoc signed (not Apple notarized); run `xattr -dr com.apple.quarantine` on first launch if blocked by Gatekeeper.

## [0.1.0-alpha2] - 2026-12-17

Local Coding Agent & shared-desktop workhorse pre-release of `prism-infer` (MIT License): closes all `alpha1` P0 defects, delivers full OpenAI/Anthropic/Predicted-Outputs/multimodal protocol parity, upgrades Desktop to isolated `prism serve` Sidecar supervision, breaks `B = 1` serialization with `< 10ms` cascading cancel, adds shared-desktop step-boundary memory yield & Direct-IO async cancel, completes Qwen4 CUDA/Metal full-GPU support (including QSA & batched prefill), and delivers the practical Vulkan cut.

### Added

- **Caching & Coding-Agent Protocol Parity**:
  - `[cache].default_salt_policy` (`loopback_shared` | `api_key_scoped` | `request_local`), OpenAI `prompt_cache_key`, Anthropic `cache_control: {"type": "ephemeral"}`, high-classification `X-Prism-No-Disk-Cache: true` isolation hard-lock, and full cache token reporting (`cached_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`).
  - OpenAI Predicted Outputs (`prediction`) wired into Metal & CUDA GPU Graph verification, incremental streaming `tool_calls` deltas, structured `tool_call_id`/`reasoning_content` template passthrough, `presence_penalty`, `parallel_tool_calls`, `logprobs`/`top_logprobs`, `logit_bias`, custom grammars (`regex`/`lark`/`gbnf`), `/v1/embeddings` `base64`, `/v1/rerank` `return_documents`, streaming `/v1/files` (`GET`/`DELETE`/streaming upload & download), `GET /v1/batches`, and full `/v1/responses` SSE event lifecycle.
  - Anthropic `/v1/messages` thinking `budget_tokens` smooth closure, `signature` & `signature_delta` multi-turn roundtrip, `disable_parallel_tool_use` grammar enforcement, structured multi-turn `tool_use`/`tool_result`, and canonical Anthropic error envelopes.
- **Multimodal & Audio**:
  - Pure-Rust `symphonia` 0.6 audio decoding (`wav`, `mp3`, `flac`, `ogg`/`vorbis`, `isomp4`/`aac`) with early HTTP 400 validation for remote/unsupported media URLs, plus per-attachment vision encoder feature caching with prefix reuse unlocked for multimodal requests.
- **CLI, Web Studio, SDK & Desktop Sidecar**:
  - `prism` CLI upgrades: multi-file repo `pull` (`--mirror`/`HF_ENDPOINT` + live progress/ETA), `ls --local` & `rm`, `serve` auto-detect `./engine.toml` (`--no-auto-config`, `--api-key`, `--cors-origin`), `run` (`--image`/`--audio`/`--json-schema`/`--kv-cache-dtype`/`--prompt-file` + aligned `<think>`/`--json`), `chat` (`/model`, `/save`), `bench` (Embedding/Rerank, CSV/JSON, Wave P0 resource & `--mix-cancel-rate` schema), and `doctor` (config/disk/port checks).
  - Real byte progress & cooperative `AtomicBool` cancellation for Studio `pull`/`pack` jobs, per-model Prometheus `/metrics` labels (removing `"all"` collapse), and `task` metadata on `GET /v1/models`.
  - `@prism-infer/sdk` SSE `AsyncIterable` helpers (`iterateSseEvents`, `streamChatCompletions`, `streamAnthropicMessages`) & `buildPrismHeaders`; Web Studio persistent multi-session `ChatPlayground` (edit & resend, export, multi-turn `tool_calls`/`tool_result`, cache header controls), `/v1/models` migration (unblocking `inference` keys), new `/v1/batches` management panel, and headless Playwright E2E tests.
  - `apps/desktop` upgraded to Tauri Sidecar Supervisor managing standalone `prism serve` child process (256-bit CSPRNG memory session token, crash isolation & in-app restart on hardware config changes, external Bridge Bearer Key auto-generation, native `fetch()` direct connection replacing `number[]` IPC array bloat, and `dialog:allow-save`), while preserving `InProcessEngine` untouched.
- **Core Scheduling, Memory Yield, Qwen4 Full-GPU & Practical Vulkan**:
  - Replaced model-wide `metal_kv_prefix` request lock with `MetalExecutionCoordinator` + `ContinuousBatchPlanner` step/chunk-level multi-slot priority interleaving, `< 10ms` cascading hardware cancellation across prefill/decode/verify, and bounded-concurrency `/v1/batches` execution with restart reconciliation.
  - Shared-desktop step-boundary memory yield (macOS Metal working set + Windows dynamic DXGI budget change notifications), physical KV & RAM expert reclamation with hysteresis recovery, and `prism_async_storage.h` cross-platform `cancel_batch` for Direct-IO / `AsyncGgufPrefetcher`.
  - Qwen4 CUDA & Metal full-GPU support: non-HC/dense variant admission, QSA sparse attention & compressed block-key cache GPU kernels, batched prefill (`batch_size > 1`), unified `ShadowSlot` atomic rollback (`QsaIndexerState` + `q4PleConvRing` + GDN), and `>256` MoE expert support (up to 1024E, replacing CUDA fixed `counts[256]` stack arrays).
  - Practical Vulkan cut: fine-grained device/queue/model locks preserving `vk_graph_alloc_buf_unlocked`, optional FP16 KV Cache SPIR-V shaders (`rope_kv_f16`/`gqa_attn_kv_f16`), attention-biased dense layer admission, and quantized prefill 1D GEMV fallback diagnostics.

### Fixed

- SWA sliding-window KV ring overwrite during tree & linear speculative verification on Metal and CUDA (`P0-1`).
- GGUF `hidden_act` metadata and tensor-structure inference (`P0-2`).
- Metal per-slot `q4PleConvRing` reset on slot switches and non-contiguous prefix reuse (`P0-3`).
- Streaming row-slice loading for fused `qkv_proj` / `gate_up_proj` eliminating 2–4× RAM spikes (`P0-4`).
- Non-loopback `/admin/v1/*` read-only route authentication enforcement and `studio_allowed_roots` guard (`P0-5`).
- `prism pull` idle timeout, `If-Range` verified resume, and release/Docker/notice/doc alignment (`P0-6`, `P0-7`).

## [0.1.0-alpha1] - 2026-12-16

Initial open-source pre-release of `prism-infer` (MIT License): a standalone local LLM inference engine and desktop app written in Rust.

### Added

- **4-crate core & ABI `210` HAL**: Safe Rust `crates/protocol`, `crates/engine`, and `crates/server` (`#![forbid(unsafe_code)]`) with `crates/hal` isolating native FFI, GGUF / Safetensors / `.prism` loaders, placement across VRAM / RAM / NVMe tiers, and unified `prism` CLI + HTTP server.
- **Hardware backends**: Built-in Apple Silicon Metal 4 (with Metal 3 fallback on M1–M4), dynamic dual-slot NVIDIA CUDA plugins (`cuda13` for R580+ / CUDA 13.0+, `cuda12` for CUDA 12.x, plus legacy fallback across `sm_75..sm_120a` via `cuDriverGetVersion`), experimental zero-SDK Vulkan plugin, and runtime CPU SIMD dispatch (`AVX-512 VNNI`, `AVX2+FMA`, `ARM64 NEON`).
- **OpenAI & Anthropic APIs**: `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/v1/files`, `/v1/batches`, and `/v1/messages` with SSE streaming, tool calling, structured outputs, multimodal input, quotas, exact response cache, and optional upstream fallback.
- **Runtime management & scheduling**: `/admin/v1/*` hot-load, unload, reconciliation, `always` / `on_demand` residency (`idle_unload_secs`), priority & prefix-aware scheduling, chunked prefill, `int8` / `fp16` / `fp8` KV cache precision, and tiered VRAM / RAM / NVMe prefix caching.
- **Diagnostics & Studio UI**: `prism doctor` (`--json`), `/healthz/devices` hardware probe fields, monochrome Web Studio (`/dashboard` via `--features embed-web-ui`), Tauri 2 desktop app (`apps/desktop`), and generated `@prism-infer/sdk`.
- **Prebuilt GUI & CLI releases**: Native GUI desktop installers (`prism-infer-gui-*`: macOS `.dmg`, Windows NSIS `-setup.exe`, Linux `.AppImage` / `.deb` with bundled HAL plugins) and scriptless standalone CLI / server archives (`prism-infer-cli-*`) across `macos-arm64`, `windows-x64`, `linux-x64`, and `linux-arm64`, with `MACOSX_DEPLOYMENT_TARGET=13.0`, Linux `glibc <= 2.35`, notice collection (`scripts/collect_notices.py`), and package verification (`scripts/verify_release.py`).
- **Deployment configs**: Single-file `engine.toml` with `prism check-config` and JSON Schema, Docker Compose (`runtime-cpu`, `runtime-vulkan`, `runtime-cuda`), and `systemd` unit.

### Security

- Role-separated API keys (`ApiKeyRole`: `inference` vs `admin`) for `/admin/v1/*` routes.
- Controlled `[server].cors_allowed_origins` defaulting to Tauri WebView origins and cross-origin browser blocking on `/admin/v1/*`.
- `[enterprise].studio_allowed_roots` directory scoping and non-loopback admin guard requiring a `role = "admin"` key in `[[enterprise.api_keys]]` for mutating and directory-scanning `/admin/v1/*` routes (`role = "inference"` keys receive `403`).
