# Changelog

All notable changes to `prism-infer` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
