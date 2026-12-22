# HAL 动态插件构建与加载指南

`crates/hal` 统一使用 **`PRISM_HAL_ABI_VERSION = 210`**。CPU 与 Apple Silicon Metal 后端直接编入主程序，NVIDIA CUDA 与 Vulkan 则通过动态共享库加载，宿主机不需要安装对应 GPU SDK。

## 1. 插件查找顺序与命名约定

启动时按以下顺序查找 HAL 插件目录：

1. CLI 参数：`prism serve --config config/engine.toml --hal-plugin-dir /path/to/hal`
2. 配置文件：`[hardware].hal_plugin_dir`（见 [config/engine.example.toml](../../config/engine.example.toml)）
3. `prism` 可执行文件所在目录（需包含 HAL 插件）
4. 环境变量：`PRISM_HAL_DIR=/path/to/hal`
5. 系统默认路径：`/usr/lib/prism-infer/hal`

各平台动态库文件名如下：

| 后端 / 槽位 | Linux | Windows | macOS | 最低驱动要求 |
| :--- | :--- | :--- | :--- | :--- |
| CUDA 13 (`cuda13`) | `libprism_hal_cuda13.so` | `prism_hal_cuda13.dll` | — | NVIDIA R580+ / CUDA 13.0+ |
| CUDA 12 (`cuda12`) | `libprism_hal_cuda12.so` | `prism_hal_cuda12.dll` | — | Linux `>= 525.60` / Windows `>= 527.41` / CUDA 12.x |
| CUDA 兜底 (`legacy`) | `libprism_hal_cuda.so` | `prism_hal_cuda.dll`（及 `libprism_hal_cuda.dll` 别名） | — | 取决于编译时使用的 CUDA Toolkit |
| Vulkan | `libprism_hal_vulkan.so` | `prism_hal_vulkan.dll` | `libprism_hal_vulkan.dylib` | 系统 Vulkan ICD（`libvulkan.so.1` / `vulkan-1.dll`） |

### CUDA 驱动自动选择（`cuDriverGetVersion`）

`prism-hal` 加载 CUDA 插件前先从宿主驱动（Linux `libcuda.so.1`、Windows `nvcuda.dll`）调用 `cuDriverGetVersion`，再决定槽位尝试顺序，并按同样规则查找 `libcublasLt.so.13`/`.12` 或 `cublasLt64_13.dll`/`12.dll`：

- **驱动 `>= 13000`（R580+ / CUDA 13.0+）**：依次尝试 `cuda13` → `legacy` → `cuda12`（Windows 同时检查 `libprism_hal_cuda.dll` 别名）。
- **驱动 `12000..12999`（Linux `>= 525.60` / Windows `>= 527.41` / CUDA 12.x）**：跳过 `cuda13` 并记录原因（需 R580+ / CUDA 13.0+），依次尝试 `cuda12` → `legacy`。
- **驱动 `< 12000` 或未找到 NVIDIA 驱动**：跳过所有 CUDA 槽位，回退到 Vulkan 或内建 CPU / Metal 后端。

插件缺失或驱动不满足要求时，程序会记录诊断信息并自动退回可用的内建后端。

### ABI 210 `struct_size` 扩展契约

`PRISM_HAL_ABI_VERSION`（及 `PRISM_ENCODER_ABI_VERSION`）保持为 `210`，面向 Phase 2 并发批处理、常驻双向编码器与超显存 MoE 分级预取的扩展描述符通过首字段 `uint32_t struct_size` 实现向后兼容的增量演进（定义见 [prism_hal_metal_graph.h](../../crates/hal/csrc/prism_hal_metal_graph.h) 与 [prism_hal_encoder_graph.h](../../crates/hal/csrc/prism_hal_encoder_graph.h)）：

- **调用方约定**：所有扩展结构体（`PrismPhase2Config`、`PrismPhase2Status`、`PrismVarlenSeqDesc`、`PrismVarlenBatchDesc`、`PrismEncoderLayerDesc`、`PrismEncoderModelDesc`、`PrismEncoderGraphVTable`、`PrismExternalMoeProviderV2Desc`）必须由调用方将首字段 `struct_size` 初始化为 `sizeof(...)`，并将保留字段 `reserved` 置 `0`。
- **被调方校验（Fail-Closed）**：插件与内建后端在入口强制校验 `struct_size >= sizeof(BaseStruct)`；对于末尾新增的可选扩展字段（如 `PrismEncoderModelDesc::pos_offset`），按 `struct_size >= offsetof(Struct, field) + sizeof(field)` 判定是否有效，若传入截断结构体、未清零保留字段或版本不匹配则立即返回错误而非越界读取。
- **扩展能力覆盖**：基于该契约支持 Phase 2 Continuous Varlen Batching（`PRISM_MAX_PAGED_SEQS = 64`、`PRISM_KV_BLOCK_SIZE = 16` CoW PagedKV、Tiled FA2/Split-K）、Resident GPU Bidirectional Encoder（BERT / ModernBERT 批量常驻推理）以及 Over-Memory Tiered MoE 异步前瞻预取（`PrismExternalMoeProviderV2Desc`）。

## 2. 编译 Vulkan 动态插件（无需 Vulkan SDK）

Vulkan 插件使用纯 C11 编写并在运行时解析符号，系统只需有 C11 编译器和目标平台 Vulkan ICD 驱动即可编译和运行。

### Linux

```sh
mkdir -p target/hal
cc -O3 -std=c11 -shared -fPIC -DPRISM_VULKAN_BUILD_PLUGIN=1 \
  -Icrates/hal/csrc \
  crates/hal/csrc/vulkan/prism_hal_vulkan.c \
  crates/hal/csrc/prism_exec_runtime.c \
  -ldl -lm -lpthread \
  -o target/hal/libprism_hal_vulkan.so
```

### Windows（MSVC / clang-cl）

```powershell
mkdir target\hal -Force
cl /O2 /LD /std:c11 /DPRISM_VULKAN_BUILD_PLUGIN=1 /Icrates\hal\csrc `
  crates\hal\csrc\vulkan\prism_hal_vulkan.c `
  crates\hal\csrc\prism_exec_runtime.c `
  /Fe:target\hal\prism_hal_vulkan.dll
```

## 3. 编译 CUDA 动态插件

编译 CUDA 插件需要 `nvcc` >= 12.8（`cuda13` 槽位需 CUDA 13.0+，`cuda12` 槽位需 CUDA 12.8+），并统一使用 `-std=c++17`、`--cudart static` 与 `-lpthread`。当 `nvcc >= 12.8` 时，[scripts/build-linux-hal.sh](../../scripts/build-linux-hal.sh)、[scripts/build-windows-hal.cmd](../../scripts/build-windows-hal.cmd)、[deploy/docker/Dockerfile](../../deploy/docker/Dockerfile) 与 GitHub Release 工作流均**默认包含 `sm_75`..`sm_120`、`compute_120` PTX 及 `sm_120a`**（Blackwell 硬件 FP4 扩展）；同时 Linux 构建默认注入 `-Xcompiler "-include crates/hal/csrc/cuda/cuda_glibc_compat.h"` 以兼容 glibc >= 2.41（对旧版 glibc 为无副作用空操作）。

> **关于默认 `sm_120a` 目标**：`sm_120a` 生成的微架构专属 SASS 为 RTX 5080 / 5090 等 Blackwell 桌面卡启用硬件 FP4 转换指令；它始终与通用的 `sm_120` 和 `compute_120` PTX 并存（而非替代），保证从 Turing 到未来架构的前向兼容。若使用较旧 CUDA（< 12.8）或需裁剪目标架构，可通过 `PRISM_CUDA_ARCHS`（Linux 脚本）或 `CUDA_ARCHS`（Docker build-arg）覆盖。

### Linux（推荐脚本与等效 `nvcc` 命令）

推荐直接使用统一构建脚本（自动探测 `nvcc` 版本并输出对应槽位）：

```sh
./scripts/build-linux-hal.sh all      # 同时编译 Vulkan 与自动匹配的 CUDA 槽位
./scripts/build-linux-hal.sh cuda13   # 显式输出 target/hal/libprism_hal_cuda13.so
./scripts/build-linux-hal.sh cuda12   # 显式输出 target/hal/libprism_hal_cuda12.so
```

等效的手动 `nvcc` 命令（按使用的 `nvcc` 版本将输出文件名设为 `libprism_hal_cuda13.so` 或 `libprism_hal_cuda12.so`，本机自用也可输出为 `libprism_hal_cuda.so`）：

```sh
mkdir -p target/hal
nvcc -std=c++17 -O3 -shared --cudart static \
  -Xcompiler -fPIC \
  -Xcompiler "-include crates/hal/csrc/cuda/cuda_glibc_compat.h" \
  -Icrates/hal/csrc -Icrates/hal/csrc/cuda \
  -gencode arch=compute_75,code=sm_75 \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  -gencode arch=compute_120a,code=sm_120a \
  crates/hal/csrc/prism_hal_cuda_plugin.cu \
  -ldl -lpthread -o target/hal/libprism_hal_cuda13.so
```

### Windows

仓库内置的 [scripts/build-windows-hal.cmd](../../scripts/build-windows-hal.cmd) 可直接编译 Vulkan 插件和指定 CUDA 槽位（`cuda` 自动识别 `nvcc` 主版本，`cuda13` / `cuda12` / `cuda-legacy` 分别输出对应 DLL，默认使用 `-std=c++17` 并包含 `sm_75..sm_120`、`compute_120` PTX 与 `sm_120a`）：

```cmd
scripts\build-windows-hal.cmd cuda13
scripts\build-windows-hal.cmd cuda12
```

需要手动调用 `nvcc` 时可执行（如需跳过 Blackwell 专属 SASS 可去掉 `sm_120a` 一行）：

```powershell
mkdir target\hal -Force
nvcc -std=c++17 -O3 -shared --cudart static -Xcompiler "/utf-8" `
  -Icrates\hal\csrc -Icrates\hal\csrc\cuda `
  -gencode arch=compute_75,code=sm_75 `
  -gencode arch=compute_80,code=sm_80 `
  -gencode arch=compute_86,code=sm_86 `
  -gencode arch=compute_89,code=sm_89 `
  -gencode arch=compute_90,code=sm_90 `
  -gencode arch=compute_120,code=sm_120 `
  -gencode arch=compute_120,code=compute_120 `
  -gencode arch=compute_120a,code=sm_120a `
  crates\hal\csrc\prism_hal_cuda_plugin.cu `
  -o target\hal\prism_hal_cuda13.dll
```

## 4. 内建 Apple Silicon Metal 后端

Apple Silicon 上的 Metal 后端直接编入主程序，不需要动态插件（整体设计见[架构说明](../architecture.md)）。运行时在支持 Metal 4 的设备上启用 Metal 4 Tensor 预填充路径，并在 M1–M4 等设备上自动回退至 Metal 3；同时内建投机验证、MoE 路由与 Over-Memory Tiered MoE 异步前瞻预取、多种 KV 缓存精度（`int8` / `fp16` / `fp8`）、Phase 2 Continuous Varlen Batching（最高 64 并发序列、CoW PagedKV、Tiled FA2/Split-K）与 Resident GPU Bidirectional Encoder。

## 5. 验证插件加载

### 离线检查：`prism doctor`

无需启动服务，可直接运行 `prism doctor`（支持 `--json` 和 `--hal-plugin-dir <dir>`）查看检测到的 NVIDIA 驱动版本、CUDA 槽位选择与跳过原因，以及最终激活的计算后端：

```sh
# 在解压目录中运行（Windows 下为 prism.exe）
./prism doctor
./prism --json doctor

# 从源码运行时指定插件目录
cargo run -p prism-server --bin prism -- doctor --hal-plugin-dir "$(pwd)/target/hal"
```

### 服务接口：`/healthz/devices`

通过 `PRISM_HAL_DIR` 指定目录并启动服务后，可请求 `/healthz/devices` 确认在线设备状态与后端能力标志：

```sh
PRISM_HAL_DIR=$(pwd)/target/hal cargo run -p prism-server --bin prism -- serve --config config/engine.toml
curl -fsS http://127.0.0.1:18100/healthz/devices
```
