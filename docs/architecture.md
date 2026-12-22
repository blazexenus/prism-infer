# prism-infer 架构说明

`prism-infer` 是一个零数据库、单文件配置驱动的本地大模型推理引擎与控制台。后端由 4 个 Rust crate（`crates/{protocol,hal,engine,server}`）组成，前端与桌面端包含 `packages/sdk`、`apps/web` 和 `apps/desktop`。

```mermaid
flowchart TB
    subgraph UI["客户端与界面"]
        DESKTOP["apps/desktop (Tauri 桌面壳)"]
        WEB["apps/web (Web 控制台)"]
        SDK["packages/sdk (OpenAPI TypeScript SDK)"]
        DESKTOP --> WEB
        WEB --> SDK
    end

    subgraph RUST["Rust 工作区 (crates/*)"]
        SERVER["crates/server (HTTP 网关 / prism CLI)"]
        ENGINE["crates/engine (模型加载 / 内存放置 / 调度 / KV 缓存 / 执行图)"]
        HAL["crates/hal (硬件抽象与 FFI · ABI 210)"]
        PROTO["crates/protocol (零 IO 协议与配置 DTO)"]
        SERVER --> ENGINE
        SERVER --> PROTO
        ENGINE --> HAL
        ENGINE --> PROTO
    end

    subgraph PLUGINS["硬件后端 (内建 + 动态插件)"]
        BUILTIN["内建: CPU SIMD / Apple Metal"]
        CUDA["prism_hal_cuda13 / cuda12 (.so / .dll)"]
        VULKAN["prism_hal_vulkan (.so / .dll / .dylib)"]
    end

    SDK -. "HTTP / SSE / OpenAPI" .-> SERVER
    HAL --> BUILTIN
    HAL -. "PRISM_HAL_DIR" .-> CUDA
    HAL -. "PRISM_HAL_DIR" .-> VULKAN
```

## 1. Rust 工作区

| Crate | 安全边界 | 核心职责 |
| :--- | :--- | :--- |
| `crates/protocol` | `#![forbid(unsafe_code)]` | OpenAI / Anthropic / 管理端点 DTO、配置结构体与版本常量，无异步运行时与 IO 依赖 |
| `crates/hal` | 唯一允许 `unsafe` | `mmap`、系统内存压力探测、异步 Direct-IO、内建 CPU / Metal 后端及 ABI `210` 动态插件加载 |
| `crates/engine` | `#![forbid(unsafe_code)]` | 模型加载（GGUF / Safetensors / `.prism`）、VRAM/RAM/NVMe 分级放置、前缀调度、KV 缓存与执行图 |
| `crates/server` | `#![forbid(unsafe_code)]` | `prism` 单二进制（`serve` 启服务；`run`/`chat`/`info`/`bench`/`ps`/`load`/`unload`/`embed`/`rerank`；`pull`/`pack`/`optimize-layout`/`check-config`/`dump-openapi`）、HTTP 服务与内嵌 Web 控制台 |

## 2. 前端与桌面端

- **`packages/sdk`**：由 `prism dump-openapi` 导出的 OpenAPI Schema 自动生成类型安全的 TypeScript 客户端，不手写双份 DTO。
- **`apps/web`**：按 [DESIGN.md](../DESIGN.md) 规范实现的轻量控制台，覆盖模型装载监控、健康检查与对话测试。
- **`apps/desktop`**：基于 Tauri 2 的跨平台桌面壳，复用 `apps/web` 构建产物并可直接拉起/托管本地 `prism` 进程。

## 3. 设计约束

1. **无数据库、单文件配置**：不依赖 PostgreSQL、Redis 或消息队列，全部运行参数集中在 `config/engine.toml`（模板见 [config/engine.example.toml](../config/engine.example.toml)）。
2. **不静态链接 GPU SDK**：主程序不静态依赖 CUDA 或 Vulkan SDK，运行时通过 `PRISM_HAL_DIR` 发现并加载动态插件，缺失时回退到可用后端或 CPU。
3. **单一版本真源**：根 `VERSION` 与 `[workspace.package].version` 同步维护，并在健康检查与协议响应中返回一致的版本号。

## 4. 硬件后端

`crates/hal` 对外暴露统一的 ABI `210` 执行接口，按平台分发至内建后端或动态插件（编译与加载方法见 [HAL 动态插件指南](guides/hal-plugins.md)）：

- **Apple Silicon（Metal）**：内建 Metal 4 后端并在 M1–M4 上自动回退 Metal 3，覆盖 GGUF、Safetensors、FP8/NVFP4、MoE（含 Over-Memory Tiered MoE 异步前瞻预取）、GDN、Gemma 4、Qwen4、批量投机验证、Phase 2 Continuous Varlen Batching（最高 64 并发序列、CoW PagedKV、Tiled FA2/Split-K）以及 Resident GPU Bidirectional Encoder。
- **NVIDIA CUDA**：通过动态插件（`cuda13` / `cuda12`）按宿主驱动自动选择，默认覆盖 `sm_75` 到 `sm_120a`（含 `compute_120` PTX），支持 CUDA Graph、FlashDecoding / Tiled FA2/Split-K、Phase 2 Continuous Varlen Batching（最高 64 并发序列、CoW PagedKV）、Resident GPU Bidirectional Encoder、Over-Memory Tiered MoE 异步前瞻预取与 `int8` / `fp16` / `fp8` KV 缓存。
- **Vulkan（实用化裁剪版）**：动态插件，无需安装 Vulkan SDK；当前面向稠密全注意力模型，MoE / GDN / PLE / QSA 会回退到 CPU。
- **CPU**：内建向量化后端，运行时按本机指令集自动分派（`AVX-512 VNNI`、`AVX2`、`ARM64 NEON`）。

> **v0.2+ 边界**：ROCm / Ascend / NPU 插件、多卡张量并行、`subprocess_shm` 子进程工作器与 Vulkan MoE/GDN/PLE 仍在后续规划中。
