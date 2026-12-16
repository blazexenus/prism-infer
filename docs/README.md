# prism-infer 文档

`prism-infer`（`0.1.0-alpha1`）的技术文档与使用指南。

## 文档目录

| 文档 | 说明 |
| :--- | :--- |
| [架构说明](architecture.md) | 4 个 Rust crate、`apps/{web,desktop}`、`packages/sdk` 与硬件后端分工 |
| [发行包与验收](guides/portable.md) | GUI 安装包、CLI 压缩包、快速验证、模型基线、维护者复测与打包命令 |
| [开发指南](guides/development.md) | 本地编译环境、前后端联调、CLI 用法与检查命令 |
| [Docker 部署](guides/docker.md) | CPU / Vulkan / CUDA 容器构建、Compose 编排与健康检查 |
| [HAL 动态插件](guides/hal-plugins.md) | CUDA / Vulkan 动态插件编译、ABI `210` 与 `PRISM_HAL_DIR` |

## 仓库规范与配置

- [视觉规范](../DESIGN.md)（黑白单色系界面与 Token 约定）
- [配置示例](../config/engine.example.toml)
- [参与贡献](../CONTRIBUTING.md)
- [安全策略](../SECURITY.md)
