# Changelog

All notable changes to `prism-infer` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
