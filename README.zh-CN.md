[English](README.md) | 简体中文

# prism-infer

用 Rust 写的本地大模型推理引擎和桌面客户端。单个二进制（`prism`）、单个配置文件（`engine.toml`），不依赖数据库或外部中间件。

当前版本为 **`0.1.0-alpha2`**（预发布版）。既可以在终端直接跑模型，也可以启动 OpenAI / Anthropic 兼容的 HTTP 服务，还带了一套轻量控制台（可内嵌在 `/dashboard`，也提供原生桌面端安装包）。

## 下载与运行

每个平台同时提供桌面客户端安装包和独立的 CLI 压缩包（详见[发行包与验收说明](docs/guides/portable.md)）：

**桌面客户端（`prism-infer-gui-*`）**
- **macOS（Apple Silicon，macOS 13+）**：`.dmg`（内建 Metal 与 CPU 后端）。当前为未公证构建，拖入 `/Applications` 后若首次启动被 Gatekeeper 拦截，执行：
  ```sh
  xattr -dr com.apple.quarantine "/Applications/Prism Infer.app"
  ```
- **Windows（x64）**：`-setup.exe`（内置 `cuda13`、`cuda12` 和 `vulkan` 插件）。
- **Linux（x64 / arm64，`glibc <= 2.35`）**：`.AppImage` 和 `.deb`（x64 内置 `cuda13`、`cuda12`、`vulkan`；arm64 内置 `vulkan`）。

**CLI / 服务端（`prism-infer-cli-*`）**

解压后直接运行 `prism`（Windows 为 `prism.exe`），不包含额外的包装启动脚本。macOS 上如果首次运行被系统拦截，在解压目录执行 `xattr -dr com.apple.quarantine .`。

```sh
# 检查本机驱动与可用计算后端
./prism doctor

# 启动本地 HTTP 服务与内嵌 Web 控制台（http://127.0.0.1:18100/dashboard）
./prism serve --config engine.toml

# 或者直接在终端运行本地模型
./prism run ./Qwen3.5-4B-Q4_K_M.gguf "用一句话解释 KV Cache" --no-think
./prism chat ./Qwen3.5-4B-Q4_K_M.gguf
```

## 硬件支持

| 后端 | 状态（`0.1.0-alpha2`） | 说明 |
| :--- | :--- | :--- |
| **Apple Silicon (Metal)** | 已支持 | 随主程序内建。支持 Metal 4 并在 M1–M4 上自动回退 Metal 3；覆盖 GGUF、Safetensors、FP8/NVFP4、MoE（最高 1024E）、GDN、Gemma 4 与 Qwen4 完整 GPU（HC/GDN/PLE/QSA + 批量 Prefill）。 |
| **NVIDIA CUDA** | 已支持 | 动态插件（`cuda13` 对应 R580+ / CUDA 13+，`cuda12` 对应 CUDA 12.x，另保留旧版兜底），启动时按宿主驱动自动选择。覆盖 `sm_75` 到 `sm_120a`，含 Qwen4 QSA/批量 Prefill 与 >256E MoE，宿主机无需安装 CUDA Toolkit。 |
| **Vulkan** | 实用化裁剪版 | 动态插件，无需 Vulkan SDK。支持模型级细粒度锁、可选 FP16/INT8 KV Cache 与带注意力偏置的稠密模型；MoE / GDN / PLE / QSA 回退至 CPU。 |
| **CPU** | 已支持 | 随主程序内建，运行时按本机指令集自动分派（`AVX-512 VNNI`、`AVX2`、`ARM64 NEON`）。 |
| **ROCm / Ascend / NPU** | 规划中 | 配置项已预留，暂未提供运行时插件。 |
| **多卡 / `B > 1` GPU 连续批处理** | 规划中 | 当前版本支持单卡 + RAM/NVMe 分级卸载，以及单序列活跃解码加多槽位 KV 前缀切换。 |

## 主要功能

- **服务端与 CLI 合一**：`prism serve` 启动 HTTP 服务；`run`、`chat`、`info`、`bench`、`embed`、`rerank`、`ps`、`load`、`unload`、`pull`、`doctor` 直接在终端使用。传入本地模型路径时在进程内直接跑，传入模型 ID 时连接正在运行的 `prism` 服务。
- **OpenAI 与 Anthropic 兼容接口**：支持 `/v1/chat/completions`、`/v1/responses`、`/v1/embeddings`、`/v1/rerank`、`/v1/files`、`/v1/batches` 和 `/v1/messages`（含流式 SSE、工具调用、结构化输出和多模态）。
- **运行时模型管理**：通过 `/admin/v1/*` 支持热加载、热卸载、批量对账以及常驻 / 按需驻留切换（可选空闲自动卸载）。
- **调度与 KV 缓存**：支持优先级与前缀匹配调度、分块预填充、可切换的 KV 缓存精度（`int8` / `fp16` / `fp8`）以及 VRAM / RAM / NVMe 分级前缀缓存。
- **内置控制台**：提供纯黑白风格的 Web 控制台（`/dashboard`）和 Tauri 2 桌面客户端（`apps/desktop`），用于管理模型、查看硬件状态和做无状态对话测试。

## 常用 CLI 示例

```sh
# 单次推理与交互式对话
prism run ./models/Qwen3.5-4B-Q4_K_M.gguf "用一句话解释 KV Cache" --no-think
echo "总结以下日志" | prism run qwen3.5-4b --max-tokens 256
prism chat ./models/Qwen3.5-4B-Q4_K_M.gguf --think

# 硬件诊断与服务控制
prism doctor
prism status
prism ps
prism load qwen3.5-4b --path /models/Qwen3.5-4B-Q4_K_M.gguf --residency on_demand
prism unload qwen3.5-4b

# 模型信息、压测、向量化与重排
prism info ./models/Qwen3.5-4B-Q4_K_M.gguf
prism bench qwen3.5-4b --warmup 1 --runs 3 --max-tokens 128
prism embed bge-m3 "hello prism" --dimensions 512
prism rerank bge-reranker --query "rust inference" "doc a" "doc b" --top-n 2

# 拉取模型并校验 SHA-256（支持 huggingface、hf-mirror、modelscope、offline）
HF_TOKEN=hf_xxx prism pull --source huggingface --repo Qwen/Qwen3-4B-GGUF \
  --file qwen3-4b-q4_k_m.gguf --out ./models --sha256 <EXPECTED_SHA256>
```

> **远程管理鉴权**：当 `prism serve` 监听在回环地址以外（如 `0.0.0.0:18100`）时，写操作与目录扫描类 `/admin/v1/*` 接口会默认拒绝，除非在 `[[enterprise.api_keys]]` 中配置了 `role = "admin"` 的密钥。远程调用时通过 `--host` / `--api-key`（或 `PRISM_HOST` / `PRISM_API_KEY`）传入。详见 [SECURITY.md](SECURITY.md)。

## 从源码构建

需要 Rust `1.99.1`（见 [rust-toolchain.toml](rust-toolchain.toml)，最低版本 `1.94.1`）、Node.js `24+`、`pnpm@11.3.0` 和 Python `3.11+`（仅用标准库）。

```sh
# 使用默认本机配置启动（127.0.0.1:18100，不预加载模型）
cp config/engine.localhost.toml config/engine.toml
cargo run --locked -p prism-server --bin prism -- check-config --config config/engine.toml
cargo run --locked -p prism-server --bin prism -- serve --config config/engine.toml
```

将 Web 控制台一起编进 `prism` 二进制：

```sh
pnpm install --frozen-lockfile
pnpm openapi:sync
pnpm --filter @prism-infer/web build
cargo run --locked -p prism-server --bin prism --features embed-web-ui -- serve --config config/engine.localhost.toml
```

启动 Tauri 桌面端开发模式：

```sh
pnpm install --frozen-lockfile
pnpm dev:desktop
```

## Docker

使用 [deploy/docker/Dockerfile](deploy/docker/Dockerfile) 可构建 `runtime-cpu`、`runtime-vulkan` 或 `runtime-cuda` 镜像，也可以直接用 Compose 启动：

```sh
# CPU 模式（绑定 127.0.0.1:18100）
docker compose -f deploy/docker/docker-compose.yml up -d --build

# NVIDIA GPU 模式
docker compose -f deploy/docker/docker-compose.yml -f deploy/docker/docker-compose.gpu.yml up -d --build
```

完整容器参数、`PRISM_HAL_DIR` 和 [systemd 配置](deploy/systemd/prism.service)见 [docs/guides/docker.md](docs/guides/docker.md)。

## 目录结构

除 `crates/hal` 负责底层 C / Metal / CUDA / Vulkan FFI（ABI `210`）外，其余 Rust crate 均禁止 `unsafe` 代码。

| 路径 | 说明 |
| :--- | :--- |
| `crates/protocol` | 零 IO 协议 DTO、OpenAPI / JSON Schema 类型与配置定义 |
| `crates/hal` | 硬件抽象层，内建 CPU / Metal 后端及 CUDA / Vulkan 动态插件加载 |
| `crates/engine` | 模型加载（GGUF、Safetensors、`.prism`）、内存放置、KV 缓存、调度器与执行图 |
| `crates/server` | HTTP 网关、`prism` CLI 与可选内嵌 Web 控制台 |
| `apps/desktop` | Tauri 2 桌面客户端壳 |
| `apps/web` | React + TypeScript 控制台前端 |
| `packages/sdk` | 根据 OpenAPI 自动生成的 TypeScript SDK（`@prism-infer/sdk`） |

## 常用开发命令

| 命令 | 说明 |
| :--- | :--- |
| `pnpm dev:server` | 用 `config/engine.localhost.toml` 启动本地 `prism serve` |
| `pnpm dev:web` | 启动 Web 控制台 Vite 开发服务 |
| `pnpm dev:desktop` | 按需启动 Vite 并运行 Tauri 桌面端 |
| `pnpm build:desktop` | 构建前端产物并编译 release 版 `prism-desktop` |
| `pnpm openapi:sync` | 导出 OpenAPI Schema 并重新生成 `packages/sdk` |
| `pnpm lint` | 运行 Biome、`scripts/check_arch.py` 和 `cargo clippy --workspace --all-targets -- -D warnings` |
| `pnpm typecheck` | 检查 `apps/web` 和 `packages/sdk` 类型 |
| `pnpm test` | 运行 Rust（`cargo nextest`）与前端测试 |
| `pnpm clean:cache` | 清理 Cargo 缓存（`cargo sweep --maxsize 15GB`）与 pnpm store |

## 文档与协议

- [文档索引](docs/README.md) · [架构说明](docs/architecture.md) · [发行包与验收](docs/guides/portable.md)
- [开发指南](docs/guides/development.md) · [Docker 部署](docs/guides/docker.md) · [HAL 动态插件](docs/guides/hal-plugins.md)
- [配置示例](config/engine.example.toml) · [Docker 配置](config/engine.docker.toml) · [配置 Schema](config/schema/engine.schema.json)
- [视觉规范](DESIGN.md) · [变更记录](CHANGELOG.md) · [参与贡献](CONTRIBUTING.md) · [安全策略](SECURITY.md)
- 基于 [MIT](LICENSE) 开源，第三方依赖声明见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。
