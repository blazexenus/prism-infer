# prism-infer Agent 工程边界（AGENTS.md）

本仓库是独立、零数据库、跨平台异构本地推理引擎 **`prism-infer`**（唯一版本真源：`VERSION`）。

## 1. 不可逾越的硬边界

1. **零数据库与零外部业务耦合**：全仓不引入外部业务控制面依赖、外部数据库或分布式中间件；版本单一真源为根 `VERSION` 与 `[workspace.package].version`。
2. **双轴六层架构边界**：
   - Rust 后端：`crates/protocol`（零 IO 契约）<- `crates/hal`（L5 硬件抽象）<- `crates/engine`（L2–L4 加载/放置/调度/推理）<- `crates/server`（L1 网关与 `prism` CLI）。严禁反向依赖。
   - 前端与壳：`apps/desktop`（Tauri 壳）、`apps/web`（UI 层）、`packages/sdk`（由 OpenAPI 自动生成，严禁手改生成文件）。
3. **安全围栏（L1–L4 100% Safe Rust，L5 唯一 `unsafe` 围栏）**：
   - `crates/protocol`、`crates/engine`、`crates/server` 强制 `#![forbid(unsafe_code)]`，禁用 `unwrap()`、`expect()`、`serde_json::json!`、业务层 `std::env::var` 与 `#[allow(...)]` 绕过。
   - `crates/hal` 是唯一允许 `unsafe` 的 C11 / Objective-C / CUDA / Vulkan FFI 隔离层，对外仅暴露安全 Rust 接口。
4. **HAL ABI 与动态插件隔离**：
   - 统一遵循 `PRISM_HAL_ABI_VERSION = 210`。
   - CUDA（`prism_hal_cuda.{dll,so}`）与 Vulkan（`prism_hal_vulkan.{dll,so,dylib}`）通过动态加载启用，严禁在 Rust 主二进制中静态链接 CUDA/Vulkan SDK。
5. **纯黑白单色系视觉与真接入红线**：
   - Web 与桌面端界面严格遵循 [DESIGN.md](DESIGN.md)（纯黑白单色系，零彩色、零组件内硬编码 Hex）。
   - 新增算子、量化、配置与端点须接入真实端到端链路，严禁孤岛模块、静默吞错或 mock 假绿。
6. **磁盘防爆与日常门禁**：
   - 禁用 `cargo clean`（使用 `pnpm clean:cache` / `cargo sweep --maxsize 15GB`）。
   - 改动后必须通过 `pnpm lint`（Biome + `cargo xtask check-arch` + `cargo clippy --workspace --all-targets -- -D warnings`）、`pnpm typecheck` 与 `pnpm test`（修改 HAL SPIR-V 着色器时额外运行 `cargo xtask check-spirv`）。

## 2. 唯一真源（SSOT）路由

- **公开文档总索引**：[docs/README.md](docs/README.md)
- **架构概览**：[docs/architecture.md](docs/architecture.md)
- **视觉规范（唯一真源）**：[DESIGN.md](DESIGN.md)
- **配置模板**：[config/engine.example.toml](config/engine.example.toml)
- **开发 / Docker / HAL 插件指南**：[docs/guides/development.md](docs/guides/development.md) · [docs/guides/docker.md](docs/guides/docker.md) · [docs/guides/hal-plugins.md](docs/guides/hal-plugins.md)
