# Docker 容器部署指南

`prism-infer` 提供纯 CPU、Vulkan GPU 与 NVIDIA CUDA 三类容器目标，均基于多阶段构建文件 `deploy/docker/Dockerfile`（默认 `ENTRYPOINT ["prism"]`、`CMD ["serve", "--config", "/etc/prism-infer/engine.toml", "--tcp", "0.0.0.0:18100"]`）。

## 1. 配置准备

镜像默认使用 `config/engine.docker.toml`（监听 `0.0.0.0:18100`、`models = []`，并通过 `studio_allowed_roots = ["/models", "/var/cache/prism-infer"]` 将 Studio 的目录扫描与模型加载限制在容器挂载目录内）。如需预声明 `[[models]]` 或自定义策略，在宿主机复制并修改配置：

```sh
cp config/engine.example.toml config/engine.toml
# 将 [server].listen 设为 "0.0.0.0:18100"，并将 [[models]].path 调整为 /models/...
```

> **非回环鉴权**：`studio_allowed_roots` 只限制文件路径范围，不会跳过鉴权。监听在回环地址之外（如 `0.0.0.0:18100`）且未在 `[[enterprise.api_keys]]` 中配置 `role = "admin"` 密钥时，写操作和目录扫描类 `/admin/v1/*` 接口会被服务端拒绝，详见 [安全策略](../../SECURITY.md)。

## 2. 构建与运行

### CPU 镜像（`runtime-cpu`）

```sh
docker build -t prism-infer:cpu -f deploy/docker/Dockerfile --target runtime-cpu .

docker run --rm -p 127.0.0.1:18100:18100 \
  -v $(pwd)/config/engine.docker.toml:/etc/prism-infer/engine.toml:ro \
  -v /path/to/models:/models:ro \
  -v /path/to/cache:/var/cache/prism-infer \
  prism-infer:cpu serve --config /etc/prism-infer/engine.toml --tcp 0.0.0.0:18100
```

### Vulkan 镜像（`runtime-vulkan`）

运行容器时映射 `/dev/dri` 渲染节点并传入 `PRISM_HAL_DIR`：

```sh
docker build -t prism-infer:vulkan -f deploy/docker/Dockerfile --target runtime-vulkan .

docker run --rm -p 127.0.0.1:18100:18100 \
  --device /dev/dri:/dev/dri \
  -e PRISM_HAL_DIR=/usr/lib/prism-infer/hal \
  -v $(pwd)/config/engine.docker.toml:/etc/prism-infer/engine.toml:ro \
  -v /path/to/models:/models:ro \
  prism-infer:vulkan serve --config /etc/prism-infer/engine.toml --tcp 0.0.0.0:18100
```

### NVIDIA CUDA 镜像（`runtime-cuda`）

需在宿主机安装 NVIDIA Container Toolkit，运行时透传 `--gpus all`：

```sh
docker build -t prism-infer:cuda -f deploy/docker/Dockerfile --target runtime-cuda .

docker run --rm --gpus all -p 127.0.0.1:18100:18100 \
  -e PRISM_HAL_DIR=/usr/lib/prism-infer/hal \
  -v $(pwd)/config/engine.docker.toml:/etc/prism-infer/engine.toml:ro \
  -v /path/to/models:/models:ro \
  -v /path/to/cache:/var/cache/prism-infer \
  prism-infer:cuda serve --config /etc/prism-infer/engine.toml --tcp 0.0.0.0:18100
```

### Docker Compose

```sh
# CPU 模式（默认绑定 127.0.0.1:18100）
docker compose -f deploy/docker/docker-compose.yml up -d --build

# NVIDIA CUDA 模式
docker compose -f deploy/docker/docker-compose.yml -f deploy/docker/docker-compose.gpu.yml up -d --build
```

## 3. 健康检查与环境变量

- **健康探针**：`GET http://127.0.0.1:18100/healthz` 与 `GET http://127.0.0.1:18100/healthz/devices`
- **监听与目录限制**：容器内使用自定义配置时将 `[server].listen` 设为 `0.0.0.0:18100`；`config/engine.docker.toml` 默认限定 `studio_allowed_roots = ["/models", "/var/cache/prism-infer"]`，若对外暴露端口请配置 `[[enterprise.api_keys]]`（`role = "admin"`）
- **上游回退密钥**：启用 `[enterprise.spillover]` 时通过 `-e PRISM_FALLBACK_KEY=...` 注入环境变量，不要把明文密钥写入配置文件
