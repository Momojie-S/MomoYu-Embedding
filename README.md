# MomoYu-Embedding

MomoYu 系列的嵌入(embedding)公共服务。把文本变成向量,供 MomoYu-Soul 等项目做记忆的语义检索。

## 设计

双通道同模型:本地 CPU 推理为主力,远端 API 兜底,两边跑的是**同一个模型**(BAAI/bge-m3),向量落在同一个空间,通道切换不需要重建向量库。

- **本地通道**:sentence-transformers 加载 HuggingFace 原版权重,CPU 推理(约 2.5GB 内存,无 GPU 需求)。数据不出机器,隐私优先
- **远端通道**:硅基流动 API(OpenAI 兼容,`BAAI/bge-m3` 当前免费)。本地模型加载失败或熔断时自动降级过去
- 所有输出统一做 L2 归一化,检索端用内积/余弦都可以

服务对外暴露 OpenAI 兼容的 `POST /v1/embeddings`,调用方永远只调这一个地址。

## 快速开始

```powershell
# 安装依赖(已在项目内配置 uv)
uv sync

# 起服务(默认 127.0.0.1:21010)
uv run momoyu-embed

# 远端兜底要配硅基流动的 key(项目根目录建 .env)
echo MOMOYU_EMBED_REMOTE_API_KEY=sk-xxx > .env
```

首次调用本地通道会从 HuggingFace 下载 bge-m3 权重(约 2.3GB)。直连不畅时用镜像:

```powershell
$env:HF_ENDPOINT='https://hf-mirror.com'; uv run momoyu-embed
```

要消除首次请求的冷启动(启动时就加载模型):

```powershell
$env:MOMOYU_EMBED_PRELOAD_LOCAL='true'; uv run momoyu-embed
```

## API

### POST /v1/embeddings

```powershell
curl http://127.0.0.1:21010/v1/embeddings `
  -H "Content-Type: application/json" `
  -d '{"input": ["莫莫鱼今天学会了做拿铁"]}'
```

响应是 OpenAI 格式:`data[i].embedding` 为 1024 维向量(与 `input` 顺序对应)。`model` 字段会被接受但忽略——用哪个模型由服务配置决定。

### GET /healthz

探活 + 各通道状态(是否可用/是否已加载/模型名)。

## 配置

环境变量前缀 `MOMOYU_EMBED_`,支持 `.env` 文件:

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `HOST` / `PORT` | `127.0.0.1` / `21010` | HTTP 监听地址 |
| `PROVIDER_ORDER` | `local,remote` | 通道顺序,排前的先试,失败自动切下一个 |
| `LOCAL_MODEL` | `BAAI/bge-m3` | 本地模型;**改动需与远端同步,否则向量不互通** |
| `PRELOAD_LOCAL` | `false` | 启动时预加载本地模型 |
| `REMOTE_BASE_URL` | `https://api.siliconflow.cn/v1` | 远端 OpenAI 兼容地址 |
| `REMOTE_API_KEY` | 空 | 未配置则远端通道视为不可用 |
| `REMOTE_MODEL` | `BAAI/bge-m3` | 远端模型 |
| `REMOTE_TIMEOUT_SECONDS` | `15` | 远端请求超时 |

## 硬件要求

- 舒适运行:任意 4 核以上 CPU + 4GB 空闲内存(fp32 原版)
- 老机器:2GB 空闲内存可用(后续可换 ONNX int8 版,接口不变)
- GPU:不需要

## 开发

```powershell
uv sync                      # 含 dev 依赖
uv run pytest                # 测试(不加载真模型,秒级完成)
```
