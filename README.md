# MomoYu-Embedding

MomoYu 系列的嵌入(embedding)公共服务。把文本变成向量,供 MomoYu-Soul 等项目做记忆的语义检索。

## 设计

多通道同模型:云端 API 优先、本地推理兜底(2026-12-05 调整,原先本地优先),所有通道跑**同一个模型**(BAAI/bge-m3),向量落在同一个空间,通道切换不需要重建向量库。

- **云端通道**:硅基流动 API(OpenAI 兼容,`BAAI/bge-m3`)。官方定价页将其标为免费——自 2024 年该平台上线 embedding 系列起持续免费至今,但平台保留调整权,并无书面永久承诺;个人量级远在免费档限流(RPM 2000–10000 / TPM 50万–1000万)之下。以后找到其他免费云端,加进 `REMOTES` 即可(见下文「加一个新云端」)
- **本地通道**:sentence-transformers 加载 HuggingFace 原版权重,CPU 推理(约 2.5GB 内存,无 GPU 需求)。数据不出机器;云端故障时自动顶上,空闲一段时间自动卸载释放内存
- 某通道发生**暂时性故障**(超时、连接失败、限流 429、请求超时 408、5xx,以及 200 但响应体不可用——不是 JSON、缺 data、向量值残缺都算)后进入冷却,冷却期内请求直接走下一个通道,不反复撞墙;4xx 拒收这类等也没用的错误不冷却;冷却过后第一次成功即解除。默认 150 秒,刻意长于调用方(MomoYu-Soul)自己的 120 秒冷却,避免「每次都先撞一次远端超时」的死循环
- **远端链总预算**:一条请求里所有远端通道合计最多等 7 秒(`REMOTE_CHAIN_BUDGET_SECONDS`),剩下的时间不够下一个远端等超时,该远端改用缩短的超时(预算减 0.5 秒)再试一次,时间实在不够才落本地;本地通道不受它管。以后再接入多少个免费云端,「云端挂了落本地」的耗时在常见故障(超时、连接失败)下都有上界,不会被「两个远端各超时一次」顶穿调用方 10 秒的单条预算。注意两点:预算只在开试前看一眼,管不住开试后的慢响应;某个远端的超时加 0.5 秒不小于预算时,它每次都以缩短的超时尝试(2026-12-05 裁定:多给一次机会,不报废),启动时会打告警提醒确认
- 所有输出统一做 L2 归一化,检索端用内积/余弦都可以

服务对外暴露 OpenAI 兼容的 `POST /v1/embeddings`,调用方永远只调这一个地址。

## 快速开始

```powershell
# 安装依赖(已在项目内配置 uv)
uv sync

# 起服务(默认 127.0.0.1:21010)
uv run momoyu-embed

# 云端通道要配硅基流动的 key(项目根目录建 .env)
echo MOMOYU_EMBED_REMOTE_API_KEY=sk-xxx > .env
```

不配 key 也能跑:云端通道自动跳过,请求直接走本地。

首次调用本地通道会从 HuggingFace 下载 bge-m3 权重(约 2.3GB)。直连不畅时用镜像;**本机实测 HF 与镜像的大文件通道都不可用,推荐魔搭直链**(见 MomoYu 项目记忆):

```powershell
$env:HF_ENDPOINT='https://hf-mirror.com'; uv run momoyu-embed
```

要消除本地通道首次请求的冷启动(启动时就加载模型;空闲卸载仍会在闲置后生效,届时内存换回冷启动):

```powershell
$env:MOMOYU_EMBED_PRELOAD_LOCAL='true'; uv run momoyu-embed
```

不预加载时有一个已知代价:本地模型不在内存里时,第一次兜底请求要现导入现加载(约 10 秒),可能超过调用方的单条超时。注意这不只发生在服务重启后——空闲卸载默认开着(闲置 30 分钟就卸载),每次闲置之后云端再挂,第一次兜底都要再付一次冷加载。想彻底避免,除了预加载还要把 `LOCAL_IDLE_UNLOAD_SECONDS` 设为 `0`(永不卸载),代价是约 2.5GB 内存常驻。

## API

### POST /v1/embeddings

```powershell
curl http://127.0.0.1:21010/v1/embeddings `
  -H "Content-Type: application/json" `
  -d '{"input": ["莫莫鱼今天学会了做拿铁"]}'
```

响应是 OpenAI 格式:`data[i].embedding` 为 1024 维向量(与 `input` 顺序对应)。`model` 字段会被接受但忽略——用哪个模型由服务配置决定。

### GET /healthz

探活 + 各通道状态。`providers` 按通道名逐一给出 `kind`(local/remote)、`available`(可用性)、`model`,本地通道额外带 `loaded`(模型当前是否在内存里,被空闲卸载后为 false):

```json
{
  "status": "ok",
  "provider_order": ["remote", "local"],
  "providers": {
    "remote": { "kind": "remote", "available": true, "model": "BAAI/bge-m3", "in_order": true, "cooldown_remaining_sec": 0 },
    "local": { "kind": "local", "available": true, "loaded": false, "model": "D:\\code\\models\\bge-m3", "in_order": true, "cooldown_remaining_sec": 0 }
  }
}
```

## 配置

环境变量前缀 `MOMOYU_EMBED_`,支持 `.env` 文件:

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `HOST` / `PORT` | `127.0.0.1` / `21010` | HTTP 监听地址 |
| `PROVIDER_ORDER` | `remote,local` | 通道顺序,排前的先试,失败自动切下一个;名字来自 `local` + 各远端的名字 |
| `LOCAL_MODEL` | `BAAI/bge-m3` | 本地模型;**改动需与远端同步,否则向量不互通** |
| `PRELOAD_LOCAL` | `false` | 启动时预加载本地模型 |
| `LOCAL_IDLE_UNLOAD_SECONDS` | `1800` | 本地模型空闲多少秒后卸载释放内存;`0` = 永不卸载 |
| `PROVIDER_COOLDOWN_SECONDS` | `150` | 通道暂时性故障(超时/连接失败/限流/408/5xx/200 但响应体不可用)后的冷却秒数,期间直接跳过;`0` = 关闭 |
| `REMOTE_CHAIN_BUDGET_SECONDS` | `7` | 一条请求里所有远端通道合计最多等多少秒,不够下一个远端等超时就直接落本地(本地通道不受限);`0` = 关闭;远端超时 + 0.5 秒不小于它时,该远端每次以「它减 0.5 秒」的缩短超时尝试,启动时告警 |
| `REMOTES` | 空 | 远端列表,JSON 数组,每项 `{"name","base_url","api_key","model","timeout_seconds"}`(默认 5 秒);配置后忽略下面的平铺变量 |
| `REMOTE_BASE_URL` | `https://api.siliconflow.cn/v1` | 单远端写法的地址(通道名固定 `remote`) |
| `REMOTE_API_KEY` | 空 | 未配置则该远端通道视为不可用 |
| `REMOTE_MODEL` | `BAAI/bge-m3` | 单远端写法的模型 |
| `REMOTE_TIMEOUT_SECONDS` | `5` | 单远端写法的请求超时;默认刻意小于调用方 10 秒的单条预算 |

单远端平铺写法向后兼容;`REMOTES` 一行放多个云端时建议整体用单引号包住、内部不加空格。

### 加一个新云端

1. 确认对方提供的也是 **BAAI/bge-m3**(OpenAI 兼容 `/v1/embeddings`)——**同模型是红线**:不同模型的向量不在同一空间,混用会互相污染检索结果;智谱 embedding-3 等其他模型因此不能进自动降级链
2. `.env` 里把 `REMOTES` 配成多项,新项起个名字;匿名免 key 的端点(如 OVHcloud)给该项配 `requires_api_key: false`
3. `PROVIDER_ORDER` 按想要的优先级把新名字排进去
4. 重启服务,`/healthz` 里确认新通道出现且 `available: true`

**实测记录(2026-12-05)**:**模力方舟([moark.com](https://moark.com),开源中国旗下)已接入为第二远端**——`https://api.moark.com/v1/embeddings`,OpenAI 兼容,1024 维,与硅基流动余弦 0.999914;免费体验访问令牌每日 100 次调用(账号级),模型页标「免费」;注意该免费实例当晚实测在抖动(间歇 503),架构上靠失败冷却兜住,挂了自动跳过、活了自动接回。OVHcloud AI Endpoints 的 bge-m3 向量达标(余弦 0.99994+)但匿名档限流「每 IP 每分钟 2 次」撞上本机共享出口 IP,安静 5 分钟后单发仍 429,默认不接。魔搭 ModelScope API-Inference:`GET /v1/models` 列出令牌实际可调的全部 40 个模型,**没有任何 embedding 模型**(网站上能搜到的 BGE 是模型仓库,不是免费 API 供给)——此路不通。

## 硬件要求

- 舒适运行:任意 4 核以上 CPU + 4GB 空闲内存(fp32 原版)
- 老机器:2GB 空闲内存可用(后续可换 ONNX int8 版,接口不变)
- GPU:不需要

## 开发

```powershell
uv sync                      # 含 dev 依赖
uv run pytest                # 测试(不加载真模型、不联网,秒级完成)
```
