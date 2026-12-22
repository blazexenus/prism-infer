# 发行包与验收说明

每个平台提供 **GUI 桌面客户端（`prism-infer-gui-*`）** 与 **CLI / 服务端压缩包（`prism-infer-cli-*`）**，下载后请核对随附的 `.sha256` / `SHA256SUMS.txt`。两者均内置 Web Studio，模型权重需单独准备（使用本地已有模型时建议放到本机 SSD）。

## 1. 两类预编译包

### GUI 桌面客户端（`prism-infer-gui-*`）

基于 Tauri 2.x 打包，对应平台的 HAL 动态插件已内置于应用资源目录：

| 平台 | 发行产物 | 系统要求与附带插件 |
| :--- | :--- | :--- |
| macOS Apple Silicon | `prism-infer-gui-*-macos-arm64.dmg` | macOS `13.0+`；内建 Metal 4/3 与 CPU Accelerate（ad-hoc 签名，未公证） |
| Windows x64 | `prism-infer-gui-*-windows-x64-setup.exe` | 内置 `prism_hal_cuda13.dll`、`prism_hal_cuda12.dll`、`prism_hal_vulkan.dll` |
| Linux x64 | `prism-infer-gui-*-linux-x64.AppImage` / `.deb` | `glibc <= 2.35`；内置 `libprism_hal_cuda13.so`、`libprism_hal_cuda12.so`、`libprism_hal_vulkan.so` |
| Linux ARM64 | `prism-infer-gui-*-linux-arm64.AppImage` / `.deb` | `glibc <= 2.35`；内置 `libprism_hal_vulkan.so` |

### CLI / 服务端压缩包（`prism-infer-cli-*`）

完整解压对应压缩包，保留 `prism` / `prism.exe`、`engine.toml`、`README.txt` 与同目录所有 HAL 插件的相对位置，包内不含额外的包装启动脚本：

| 平台 | 主程序与直连命令 | 加速路径（自动探测顺序） |
| :--- | :--- | :--- |
| Windows x64 | `prism.exe doctor` / `prism.exe serve --config engine.toml` | `CUDA 13 -> CUDA 12 -> Vulkan -> CPU`（打包 `cuda13` / `cuda12` / `vulkan` DLL） |
| macOS Apple Silicon | `./prism doctor` / `./prism serve --config engine.toml` | `Metal 4/3 -> CPU`（内建 Metal 与 CPU Accelerate） |
| Linux x64 | `./prism doctor` / `./prism serve --config engine.toml` | `CUDA 13 -> CUDA 12 -> Vulkan -> CPU`（打包 `cuda13` / `cuda12` / `vulkan` `.so`） |
| Linux ARM64 | `./prism doctor` / `./prism serve --config engine.toml` | `Vulkan -> CPU`（打包 `vulkan` `.so`） |

> **macOS Gatekeeper 说明**：当前 macOS GUI 与 CLI 包均为 ad-hoc 签名、未经过 Apple Developer 公证（notarization）。若首次启动被系统拦截，按对应包类型清除隔离属性：
>
> ```sh
> # GUI 桌面应用（拖入 Applications 后）
> xattr -dr com.apple.quarantine "/Applications/Prism Infer.app"
>
> # CLI 压缩包（在解压目录内执行）
> xattr -dr com.apple.quarantine .
> ```

## 2. CLI 快速启动与验证

0. **硬件与驱动预检**：在 CLI 解压目录运行 `./prism doctor`（Windows 为 `prism.exe doctor`），查看实际探测到的 CUDA 驱动、可用后端和默认加速路径。
1. **启动服务与内嵌 Web Studio**：运行 `./prism serve --config engine.toml`（Windows 为 `prism.exe serve --config engine.toml`），打开 `http://127.0.0.1:18100/dashboard` 扫描模型目录并加载权重。
2. **终端直接推理**：
   ```sh
   ./prism run "/path/to/Qwen3.5-4B-Q4_K_M.gguf" "Explain KV cache in one sentence"
   ./prism chat "/path/to/Qwen3.5-4B-Q4_K_M.gguf"
   ```
3. **接口核对**：`http://127.0.0.1:18100/healthz` 确认服务响应；`http://127.0.0.1:18100/v1/models` 核对 `runtime_status` 为 `ready` 以及 `active_backend` 是否符合预期。空配置启动后模型列表为空属于正常现象。
4. **发送短答请求验证**（将 `local` 换成实际加载的模型 ID），按 `Ctrl+C` 停止服务：

```sh
curl -fsS http://127.0.0.1:18100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"只输出数字。17 加 25 等于多少？"}],"enable_thinking":false,"temperature":0,"max_tokens":32}'
```

升级时请解压到新目录，先用包内默认配置试跑再迁移自定义配置，并保留上个版本目录以便回退，不要混用不同版本的插件。

服务默认监听回环地址。端口冲突时修改 `engine.toml` 的 `server.listen` 并同步调整访问地址；Unix（macOS/Linux）支持通过 `server.uds_path` 监听 Unix Domain Socket，Windows 仅支持 TCP（非空 `server.uds_path` 会被拒绝）。需要预设模型时参考包内 `engine.example.toml`，用 `[[models]]` 替换空的 `models = []`。

## 3. 模型基线与配置要点

| 用途 | 模型与格式 | 验收重点 |
| :--- | :--- | :--- |
| 首次安装与回归 | `Qwen3.5-4B Q4_K_M` | GDN、短答、思考内容分离、中文与 JSON |
| 第二种架构 | `Gemma 4 E2B Q4_0 IT` | PLE、原生模板与多轮结束标记 |
| 较大 MoE | `Qwen3.5-35B-A3B Q4_K_M`、`Gemma 4 26B Q4_0 IT` | 首次装载、首请求与预热后请求分别计时 |
| Vulkan 兼容 | `Qwen3-4B Q4_K_M` | 稠密注意力、插件选择与前缀缓存 |
| 装载前检查 | `Qwen4-35B-A3B Safetensors` | 分片索引、架构识别、模板与分词（生成质量需单独验证） |

- 驱动与系统基线以包内 `BUILD.txt` 为准（记录构建 SHA、内建后端、打包插件及版本要求：CUDA 13 需 NVIDIA 驱动 `>= R580 / CUDA 13.0`；CUDA 12 需 `>= 525.60` Linux / `>= 527.41` Windows / CUDA 12.0；Linux 要求 `glibc <= 2.35`）。预编译包无需编译工具链，GPU 仍需安装对应驱动。Vulkan 目前面向稠密全注意力模型，GDN、PLE、MoE 的自动选择可能落在 CPU；使用 CUDA 或 Metal 时也建议通过 `prism doctor` 或 `/v1/models` 核对实际后端。
- 普通与流式对话均支持 `enable_thinking`，显式布尔值优先于 `reasoning_effort`，`none` 表示关闭思考。开启思考时，较小的 `max_tokens` 预算可能全部用于 `reasoning_content`（需模型模板支持）。
- `residency = "on_demand"` 启动时只登记模型，首个请求触发加载。设置 `idle_unload_secs` 后，后台确认无在途请求才开始空闲计时；未设置时不自动卸载。
- `mtp_steps = "auto"` 上限为 3，`"0"` 关闭，`"1"` 至 `"7"` 指定草稿上限；实际是否生效取决于模型与后端，分页卸载路径不启用。
- 前缀缓存默认隔离策略由 `[cache].default_salt_policy` 控制（默认 `loopback_shared` 在回环监听下共享本地前缀，可选 `api_key_scoped` 按 API Key `scope` 共享，或 `request_local` 强制逐请求隔离且不写入 `ExactCache`）。无鉴权的非回环监听会自动隔离匿名请求；调用方也可显式传入 `x-prism-cache-salt`、`prompt_cache_key` 或 Anthropic `cache_control` 指定复用域，而高密硬锁 `X-Prism-No-Disk-Cache=true` 在未显式传入 `x-prism-cache-salt` 时会强制落入 `request_local` 隔离。可通过 `usage.prompt_tokens_details.cached_tokens` 核对命中。Metal 与 CUDA 后端已支持 Phase 2 Continuous Varlen Batching（最高 64 并发序列）、CoW PagedKV 分页复用与 Tiled FA2/Split-K 注意力（Vulkan 仍为单序列稠密路径）；压力回收覆盖可释放的 KV 余量及空闲块/槽位，活跃序列整体换出和重算待后续实现。

## 4. 维护者复测

在源码根目录运行（内置纯 Rust `cargo xtask`，无需 Python），参数指向解压后的 CLI 目录。命令会校验 `engine.toml` 并执行 `prism --json doctor`，随后启动临时本地服务核对 Studio 资源、鉴权边界与实际后端；传入 `--model` 时会检验普通与流式短答及结束标记，先验证默认前缀缓存复用再注入唯一 `X-Prism-Cache-Salt` 预热 1 次并冷跑计时 3 次（要求无缓存命中且生成 32 个 token，记录客户端整次请求耗时，包含预填充与网络开销）。对比结果前请确认模型文件、后端、思考模式、输入 token 数和输出摘要一致：

```sh
cargo xtask verify-release "$PACKAGE" --allow-no-model
cargo xtask verify-release "$PACKAGE" --model "$GGUF" --backend metal
cargo xtask verify-release "$PACKAGE" --model "$GGUF" --backend cpu --thinking --runs 5
```

## 5. 生成发行候选包

[Release Packages 工作流](../../.github/workflows/release.yml) 可手动运行或由匹配 `VERSION` 的 `v` 标签触发。各平台会基于锁文件同时构建 **CLI 压缩包（`prism-infer-cli-*`）** 与 **GUI 原生安装包（`prism-infer-gui-*`）**，对 CLI 包试跑空配置验收（`cargo xtask verify-release ... --allow-no-model`），并将 `prism` / `prism.exe` Sidecar 与对应 HAL 插件一同打入 GUI 资源目录，最后上传产物与 `.sha256`（Linux x64 任务同时生成同版源码归档）。

本地打包命令示例（以 `macos-arm64` 为例）：

```sh
pnpm install --frozen-lockfile
pnpm --filter @prism-infer/web build

# 1. 构建并打包 CLI（含内嵌 Web Studio）
cargo build --locked --release -p prism-server --bin prism --features embed-web-ui
cargo xtask collect-notices
cargo xtask package-release macos-arm64 --mode cli --binary target/release/prism

# 2. 暂存 Sidecar 并构建收集 GUI 原生安装包（Tauri 2.x）
mkdir -p target/gui-stage/sidecar
cp target/release/prism target/gui-stage/sidecar/prism
chmod +x target/gui-stage/sidecar/prism
cargo xtask write-tauri-gui-config --sidecar "../../target/gui-stage/sidecar/prism"
(cd apps/desktop && pnpm dlx @tauri-apps/cli@2 build --ci --features desktop-shell --bundles dmg --config ../../target/tauri-gui-config.json)
cargo xtask package-release macos-arm64 --mode gui --bundle-dir target/release/bundle
```

其他平台将平台名替换为 `windows-x64`、`linux-x64` 或 `linux-arm64`（Windows CLI 与 Sidecar 主程序带 `.exe`）。打包前将匹配的插件放在 `target/hal`：`cargo xtask package-release ... --mode cli` 会将同目录存在的 `cuda13`、`cuda12`、legacy `cuda` 与 `vulkan` 插件打入 CLI 压缩包；`apps/desktop/tauri.conf.json` 默认不包含平台特定的 `bundle.resources`，本地或 CI 打包 GUI 时需通过 `cargo xtask write-tauri-gui-config`（传入 `--sidecar` 与平台对应的 `--hal-glob`）生成 `target/tauri-gui-config.json`，将 Sidecar 注入 `sidecar/` 并将匹配平台的 HAL 插件注入 `hal/` 资源目录。Windows x64 可在开发者命令提示符运行 `scripts\build-windows-hal.cmd cuda`（或显式传入 `cuda13` / `cuda12` / `cuda-legacy`）构建 Vulkan 与 `sm_75`..`sm_120a` CUDA 插件；Linux 构建见 [HAL 动态插件指南](hal-plugins.md)。交付前复核第三方许可、源码对应关系、平台签名和驱动兼容范围。
