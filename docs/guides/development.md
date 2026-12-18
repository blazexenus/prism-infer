# 本地开发与联调指南

本指南说明如何在本地搭建 `prism-infer` 的 Rust 引擎、TypeScript SDK、Web 控制台与桌面端开发环境。

## 1. 前置工具

| 工具 | 要求 | 用途 |
| :--- | :--- | :--- |
| Rust Toolchain | `1.99.1`（Edition 2024） | 编译 `crates/{protocol,hal,engine,server}` 与 `apps/desktop` |
| Node.js 与 `pnpm` | `24` 与 `11.3.0` | 管理 `apps/web` 与 `packages/sdk` 工作区 |
| `cargo xtask`（内置） | Rust 工作区子命令 | 运行 `check-arch`、`check-spirv` 与发布流水线检查 |
| `cargo-nextest`（推荐） | 最新稳定版 | 加速运行工作区测试 |

## 2. 初始化配置

```sh
pnpm install --frozen-lockfile
cp config/engine.localhost.toml config/engine.toml
cargo run -p prism-server --bin prism -- check-config --config config/engine.toml
```

`*.local.toml` 与 `engine.toml` 均已在 `.gitignore` 中忽略，可按需在本地修改。

## 3. 日常联调

### 服务端、Web 与桌面端

```sh
# 1) 启动本地推理服务（读取 config/engine.localhost.toml，默认监听 127.0.0.1:18100）
pnpm dev:server

# 2) 启动 Web 控制台开发服务（127.0.0.1:5174，支持热重载）
pnpm dev:web

# 3) 启动 Tauri 桌面端（按需自动拉起 127.0.0.1:5174 Vite 服务后再运行 desktop-shell）
pnpm dev:desktop
```

使用个人配置启动后端时执行：

```sh
cargo run --locked -p prism-server --bin prism -- serve --config config/engine.toml
```

### 同步 OpenAPI 与 SDK

修改 `crates/protocol` 或 `crates/server` 的 HTTP 接口结构后，重新生成 `packages/sdk`：

```sh
pnpm openapi:sync
```

## 4. `prism` CLI 用法

`run`、`chat`、`info`、`bench`、`embed`、`rerank` 支持本地与远程路由：未指定 `--host`（或 `--remote` / `PRISM_HOST`）且参数为本地 `.gguf` / `.prism` / Safetensors 路径时直接在进程内执行；传入模型 ID 或指定远程地址时通过 HTTP 请求目标 `prism` 服务。

```sh
PRISM="cargo run --locked -p prism-server --bin prism --"

# 推理与交互对话（chat 支持 """ 多行输入及 /help /think /params /stats）
$PRISM run ./models/Qwen3.5-4B-Q4_K_M.gguf "用一句话解释 KV Cache" --no-think
echo "总结以下日志" | $PRISM run qwen3.5-4b --max-tokens 256
$PRISM chat ./models/Qwen3.5-4B-Q4_K_M.gguf --think

# 服务状态与模型热装卸
$PRISM status
$PRISM ps
$PRISM load qwen3.5-4b --path /models/Qwen3.5-4B-Q4_K_M.gguf --residency on_demand
$PRISM unload qwen3.5-4b

# 元信息、压测、向量化与重排
$PRISM info ./models/Qwen3.5-4B-Q4_K_M.gguf
$PRISM bench qwen3.5-4b --warmup 1 --runs 3 --max-tokens 128
$PRISM embed bge-m3 "hello prism" --dimensions 512
$PRISM rerank bge-reranker --query "rust inference" "doc a" "doc b" --top-n 2

# 拉取模型并校验 SHA-256（支持 huggingface、hf-mirror、modelscope、offline）
HF_TOKEN=hf_xxx $PRISM pull --source huggingface --repo Qwen/Qwen3-4B-GGUF \
  --file qwen3-4b-q4_k_m.gguf --out ./models --sha256 <EXPECTED_SHA256>
```

> **远程管理鉴权**：当 `prism serve` 监听在 `127.0.0.1` / `[::1]` / `localhost` 以外的地址时，写操作和目录扫描类 `/admin/v1/*` 接口（含远程 `load` / `unload`）会默认拒绝，除非在 `[[enterprise.api_keys]]` 中配置了 `role = "admin"` 密钥。远程管理请通过 `--host` / `--api-key`（或 `PRISM_HOST` / `PRISM_API_KEY`）传入管理员密钥，详见 [安全策略](../../SECURITY.md)。

## 5. 检查与构建命令

```sh
# 格式化（Biome + rustfmt）
pnpm format

# 静态检查（Biome + cargo xtask check-arch + cargo clippy --workspace --all-targets -- -D warnings）
pnpm lint

# 校验 HAL 内置 Vulkan SPIR-V 头文件与生成器一致
cargo xtask check-spirv

# 类型检查与测试
pnpm typecheck
pnpm test

# 构建前端产物与 Rust 工作区
pnpm build

# 构建 Web Studio 并编译 Tauri 桌面端（--features desktop-shell）
pnpm build:desktop

# 清理 Cargo 缓存（cargo sweep --maxsize 15GB）与 pnpm store（避免执行 cargo clean）
pnpm clean:cache
```
