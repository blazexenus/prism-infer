# Security Policy

[English](#english) | [简体中文](#简体中文)

## English

### Security Controls

`prism-infer` is designed for local and private deployments with the following built-in protections:

- **Safe Rust Core (`#![forbid(unsafe_code)]`)**: `crates/protocol`, `crates/engine`, `crates/server`, and `apps/desktop` forbid `unsafe` code. Native FFI is isolated inside `crates/hal` behind `PRISM_HAL_ABI_VERSION = 210`.
- **Role-Separated API Keys (`ApiKeyRole`)**: Keys in `[[enterprise.api_keys]]` distinguish `role = "inference"` from `role = "admin"`. When authentication is enabled, `/admin/v1/*` routes only accept `admin` keys.
- **Filesystem Path Scoping & Non-Loopback Admin Guard**: `[enterprise].studio_allowed_roots` restricts which directories Studio can scan or load models from; it does not bypass authentication. When binding outside loopback, mutating and directory-scanning `/admin/v1/*` routes are rejected (`403`) unless `[[enterprise.api_keys]]` includes at least one `role = "admin"` key (`role = "inference"` keys are rejected with `403`).
- **CORS & Cross-Origin Admin Protection**: `[server].cors_allowed_origins` defaults to Tauri WebView origins (`tauri://localhost`, `http://tauri.localhost`, `https://tauri.localhost`) rather than a wildcard, and `/admin/v1/*` rejects unauthorized cross-origin browser requests.
- **No Database & Buffer Zeroing**: There is no external database or telemetry. Request headers (`X-Prism-No-Disk-Cache`, `X-Prism-Cache-Salt`) isolate sensitive prompts from L3 NVMe prefix caches, scratch buffers are zeroed on drop via RAII guards, fallback upstream credentials reference env var names (`api_key_env`), and configured API keys are stored as SHA-256 digests (`key_sha256`).

### Reporting a Vulnerability

If you find a security issue (such as admin auth bypass, memory safety bugs, cross-tenant cache leakage, path traversal, or plugin loading issues), **do not open a public GitHub Issue or share exploit PoCs publicly**.

Please report it through **GitHub Private Vulnerability Reporting**:

1. Open the `prism-infer` repository on GitHub.
2. Go to **Security** -> **Advisories** -> **Report a vulnerability** (`/security/advisories/new`).
3. Include:
   - Affected component paths and version (from `VERSION`)
   - Minimal reproduction steps, sanitized config, or PoC
   - Expected impact and any suggested fix

### Response Targets

- **Acknowledgment**: Within **72 hours**.
- **Initial triage**: Within **7 days**, covering severity and affected versions.
- **Fix & disclosure**: Coordinated privately in the GitHub Security Advisory, with release notes and optional reporter credit once patched.

## 简体中文

### 安全边界

`prism-infer` 面向本地和私有化部署，默认启用以下安全机制：

- **Safe Rust 主体（`#![forbid(unsafe_code)]`）**：`crates/protocol`、`crates/engine`、`crates/server` 和 `apps/desktop` 均禁止 `unsafe` 代码，原生 FFI 仅集中在 `crates/hal`（`PRISM_HAL_ABI_VERSION = 210`）。
- **API Key 角色隔离（`ApiKeyRole`）**：`[[enterprise.api_keys]]` 区分 `role = "inference"` 与 `role = "admin"`；开启鉴权后，`/admin/v1/*` 接口仅放行 `admin` 密钥。
- **目录白名单与非回环管理保护**：`[enterprise].studio_allowed_roots` 仅用于限制 Studio 扫描目录和加载模型的路径范围，不豁免鉴权。当服务监听在非回环地址时，写操作和目录扫描类 `/admin/v1/*` 接口默认拒绝（`403`），除非 `[[enterprise.api_keys]]` 中配置了至少一个 `role = "admin"` 密钥（`role = "inference"` 密钥同样返回 `403`）。
- **受控 CORS 与跨站拦截**：`[server].cors_allowed_origins` 默认只允许 Tauri WebView 源（`tauri://localhost`、`http://tauri.localhost`、`https://tauri.localhost`），`/admin/v1/*` 会拒绝未授权的跨站浏览器请求。
- **零数据库与内存清零**：不依赖外部数据库，也不做遥测上报。请求可通过 `X-Prism-No-Disk-Cache` 和 `X-Prism-Cache-Salt` 避免敏感上下文写入 L3 NVMe 前缀缓存；临时敏感缓冲在销毁时通过 RAII 守卫清零；上游回退凭证仅配置环境变量名（`api_key_env`），本地 API Key 仅保存 SHA-256 摘要（`key_sha256`）。

### 漏洞反馈

如果发现安全漏洞（例如管理接口越权、内存安全问题、缓存隔离失效、路径穿越或插件加载问题），**请勿提交公开 GitHub Issue 或公开 PoC**。

请通过 **GitHub 私有漏洞报告（Private Vulnerability Reporting）** 提交：

1. 打开 `prism-infer` GitHub 仓库。
2. 进入 **Security** -> **Advisories** -> **Report a vulnerability**（`/security/advisories/new`）。
3. 尽量附带：
   - 受影响的组件路径与版本号（见 `VERSION`）
   - 最小复现步骤、脱敏后的配置或 PoC
   - 潜在影响与修复建议

### 处理时限

- **确认受理**：收到报告后 **72 小时内**。
- **初步定级**：**7 天内**完成复现与受影响版本确认。
- **修复发布**：通过 GitHub Security Advisory 私有协作修复并发布更新，征得同意后在公告中致谢。
