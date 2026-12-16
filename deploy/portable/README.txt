Prism Infer CLI / Server | 本机运行 · Local use

1. 完整解压 CLI 压缩包，保持 prism / prism.exe、engine.toml 与同目录 HAL 动态插件（.dll / .so）的相对位置。
   如需桌面客户端安装程序，请下载同版本的 GUI 安装包（prism-infer-gui-*：macOS .dmg、Windows -setup.exe、Linux .AppImage/.deb）。
2. 在解压目录先运行硬件探针确认本机可用后端与驱动路由：
   macOS / Linux: ./prism doctor
   Windows:       prism.exe doctor
3. 启动本地 HTTP 服务与内置 Web Studio（默认监听 127.0.0.1:18100）：
   macOS / Linux: ./prism serve --config engine.toml
   Windows:       prism.exe serve --config engine.toml
   保持终端打开，访问 http://127.0.0.1:18100/dashboard 加载本机模型；按 Ctrl+C 停止。
   端口被占用时修改 engine.toml 中的 server.listen，访问地址同步调整。
4. 也可直接通过终端运行单次推理、交互对话或检查模型状态（无需启动额外包装脚本）：
   macOS / Linux: ./prism run "/path/to/Qwen3.5-4B-Q4_K_M.gguf" "Explain KV cache in one sentence"
                  ./prism chat "/path/to/Qwen3.5-4B-Q4_K_M.gguf"
   Windows:       prism.exe run "D:\Models\Qwen3.5-4B-Q4_K_M.gguf" "Explain KV cache in one sentence"
                  prism.exe chat "D:\Models\Qwen3.5-4B-Q4_K_M.gguf"
   在 http://127.0.0.1:18100/v1/models 检查 runtime_status 与 active_backend。

默认只监听回环地址。没有内置权重，不需要 Rust、Node、Python 或 CUDA 编译器。
自动探测顺序：
- Windows / Linux：CUDA 13 -> CUDA 12 -> Vulkan -> CPU（同目录已打包可用的 cuda13 / cuda12 / vulkan 插件）
- macOS Apple Silicon：Metal 4/3 -> CPU（内建 Metal 与 CPU Accelerate，无需外部插件）
macOS 构建为 ad-hoc 未签名/未公证；若首次运行被 Gatekeeper 拦截，请在解压目录执行：
  xattr -dr com.apple.quarantine .
（若使用 GUI .dmg 拖入 /Applications，可执行：xattr -dr com.apple.quarantine "/Applications/Prism Infer.app"）
GPU 仍需匹配的驱动。Qwen3.5 和 Gemma 4 建议使用 CUDA 或 Metal，Vulkan 对这些结构会回退 CPU。
Qwen 系列短答建议传 enable_thinking=false（或终端加 --no-think）。配置示例见 engine.example.toml。
使用大模型前请先核对可用内存。推荐先复制模型到本机 SSD，避免通过网络随机读取专家权重。

Extract the entire CLI archive and keep prism / prism.exe, engine.toml, and any bundled HAL
plugins (.dll / .so) together. For a native desktop installer instead, use the matching
prism-infer-gui-* release (.dmg on macOS, -setup.exe on Windows, .AppImage/.deb on Linux).

Quick commands inside the extracted directory:
- Inspect detected backends & drivers:
  ./prism doctor                     (macOS / Linux)
  prism.exe doctor                   (Windows)
- Start HTTP daemon + embedded Web Studio (http://127.0.0.1:18100/dashboard):
  ./prism serve --config engine.toml (macOS / Linux)
  prism.exe serve --config engine.toml (Windows)
- Run direct terminal inference or interactive chat:
  ./prism run "/path/to/model.gguf" "Explain KV cache in one sentence"
  ./prism chat "/path/to/model.gguf"

Check runtime_status and active_backend at http://127.0.0.1:18100/v1/models. Press Ctrl+C to stop.
Auto-probing selects CUDA 13 -> CUDA 12 -> Vulkan -> CPU on Windows/Linux, or Metal 4/3 -> CPU
on macOS.
macOS builds are ad-hoc unsigned (no Apple Developer notarization); if Gatekeeper blocks launch,
run `xattr -dr com.apple.quarantine .` inside the extracted CLI directory (or
`xattr -dr com.apple.quarantine "/Applications/Prism Infer.app"` for the GUI app).
No compiler or model weights are included. Optional GPU plugins require compatible drivers.
See BUILD.txt for included plugins, driver/OS requirements, and source archive; LICENSE and
THIRD_PARTY_NOTICES for terms.
