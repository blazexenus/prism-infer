# Contributing to prism-infer

[English](#english) | [简体中文](#简体中文)

## English

Thanks for contributing to `prism-infer`. This project is licensed under **MIT**, and issues and pull requests are welcome.

### Prerequisites

- **Rust**: `1.99.1` (Edition 2024, pinned in [rust-toolchain.toml](rust-toolchain.toml)); `cargo-nextest` and `cargo-sweep` recommended
- **Node.js & pnpm**: Node.js `24+` and `pnpm@11.3.0` (for `apps/web` and `packages/sdk`)
- **Workspace automation**: Built-in Rust `cargo xtask` (`xtask/`) and `crates/hal/tools/spirv-gen` (zero Python dependency)
- **Optional GPU toolchains**: Xcode Command Line Tools (macOS Metal), CUDA Toolkit `12.8+` (CUDA plugin), or a C11 compiler (Vulkan plugin)

### Code & Architecture Rules

1. **Crate boundaries**:
   - `crates/protocol` stays zero-IO (no `tokio`, `axum`, `reqwest`, or `libc`).
   - `crates/protocol`, `crates/engine`, `crates/server`, and `apps/desktop` forbid `unsafe`, `unwrap()`, `expect()`, `serde_json::json!`, and scattered `std::env::var` reads.
   - `crates/hal` is the only `unsafe` FFI boundary (`PRISM_HAL_ABI_VERSION = 210`) and exposes safe Rust interfaces upward.
2. **API contracts & UI**:
   - After changing HTTP endpoints or DTOs in `crates/protocol` or `crates/server`, run `pnpm openapi:sync` to regenerate `packages/sdk`. Do not hand-edit generated files.
   - Frontend changes in `apps/web` must follow the monochrome design system in [DESIGN.md](DESIGN.md).
3. **Tests**:
   - New model ops, quantization formats, config options, and UI flows need reproducible tests rather than silent fallbacks or mock-only coverage.

### Pre-PR Checks

Run these checks locally before opening a pull request:

```sh
pnpm format
pnpm lint           # Biome + cargo xtask check-arch + cargo clippy --workspace --all-targets -- -D warnings
pnpm typecheck
pnpm test
pnpm build:desktop  # Needed when changing apps/desktop or embedded web assets
```

### Licensing

By submitting a contribution, you agree that your work is licensed under the [MIT License](LICENSE).

## 简体中文

感谢参与 `prism-infer` 的开发。本项目使用 **MIT** 协议，欢迎提交 Issue 和 Pull Request。

### 开发环境

- **Rust**：`1.99.1`（Edition 2024，锁定在 [rust-toolchain.toml](rust-toolchain.toml)），建议安装 `cargo-nextest` 和 `cargo-sweep`
- **Node.js / pnpm**：Node.js `24+` 与 `pnpm@11.3.0`（用于 `apps/web` 和 `packages/sdk`）
- **工程自动化**：内置纯 Rust `cargo xtask`（`xtask/`）与 `crates/hal/tools/spirv-gen`（无需 Python）
- **可选 GPU 工具链**：Xcode Command Line Tools（macOS Metal）、CUDA Toolkit `12.8+`（CUDA 插件）或 C11 编译器（Vulkan 插件）

### 架构与编码约定

1. **Crate 分层**：
   - `crates/protocol` 保持零 IO，不引入 `tokio`、`axum`、`reqwest`、`libc` 等依赖。
   - `crates/protocol`、`crates/engine`、`crates/server` 和 `apps/desktop` 禁用 `unsafe`、`unwrap()`、`expect()`、`serde_json::json!` 和散落的 `std::env::var`。
   - `crates/hal` 是唯一允许 `unsafe` FFI 的边界层（`PRISM_HAL_ABI_VERSION = 210`），向上只暴露安全 Rust 接口。
2. **接口契约与前端**：
   - 修改 `crates/protocol` 或 `crates/server` 中的 HTTP 路由或 DTO 后，运行 `pnpm openapi:sync` 重新生成 `packages/sdk`，不要手改生成文件。
   - `apps/web` 的界面改动需遵循 [DESIGN.md](DESIGN.md) 中的黑白单色规范。
3. **测试要求**：
   - 新增算子、量化格式、配置项或界面交互应附带可复现的测试，不使用静默降级或仅测 mock 糊弄覆盖。

### 提交前检查

提 PR 前请在本地跑完以下检查：

```sh
pnpm format
pnpm lint           # Biome + cargo xtask check-arch + cargo clippy --workspace --all-targets -- -D warnings
pnpm typecheck
pnpm test
pnpm build:desktop  # 修改 apps/desktop 或内嵌前端资源时执行
```

### 许可协议

向本仓库提交的贡献均适用 [MIT License](LICENSE)。
