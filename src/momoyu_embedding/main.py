"""HTTP 入口。

对外暴露 OpenAI 兼容的 /v1/embeddings(MomoYu-Soul 等调用方只认这一个地址),
以及 /healthz 用于探活和查看各通道状态。
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from momoyu_embedding.config import Settings, settings
from momoyu_embedding.providers.local import LocalProvider
from momoyu_embedding.providers.remote import RemoteProvider
from momoyu_embedding.service import EmbedService

logger = logging.getLogger("momoyu_embedding")


def _looks_like_hf_model_id(name: str) -> bool:
    """形如 org/name 的 HF 模型 ID。本地路径(盘符、反斜杠)没法和远端 ID 严格比对。"""
    return name.count("/") == 1 and "\\" not in name and ":" not in name


def build_service(cfg: Settings) -> tuple[EmbedService, dict[str, LocalProvider | RemoteProvider]]:
    """按配置的通道顺序组装服务,返回服务和供 /healthz 查看的 provider 表。"""
    providers: dict[str, LocalProvider | RemoteProvider] = {
        "local": LocalProvider(cfg.local_model, idle_unload_seconds=cfg.local_idle_unload_seconds),
    }
    for remote_cfg in cfg.resolved_remotes():
        if not remote_cfg.name.strip():
            raise ValueError("远端通道名不能是空白")
        if remote_cfg.name == "local" or remote_cfg.name in providers:
            raise ValueError(f"通道名 {remote_cfg.name!r} 重复(local 和每个远端的名字都必须唯一)")
        if remote_cfg.model != cfg.local_model and _looks_like_hf_model_id(cfg.local_model):
            logger.warning(
                "远端 %s 的模型 (%s) 与本地 (%s) 不同:两边向量不在同一空间,切换时向量库不兼容",
                remote_cfg.name,
                remote_cfg.model,
                cfg.local_model,
            )
        providers[remote_cfg.name] = RemoteProvider(
            base_url=remote_cfg.base_url,
            api_key=remote_cfg.api_key,
            model=remote_cfg.model,
            timeout_seconds=remote_cfg.timeout_seconds,
            name=remote_cfg.name,
            requires_api_key=remote_cfg.requires_api_key,
        )
    order = [name.strip() for name in cfg.provider_order.split(",") if name.strip()]
    unknown = [name for name in order if name not in providers]
    if unknown:
        raise ValueError(f"provider_order 里出现了未知的通道名: {unknown},可选: {', '.join(sorted(providers))}")
    duplicated = sorted({name for name in order if order.count(name) > 1})
    if duplicated:
        raise ValueError(f"provider_order 里重复出现了通道名: {duplicated},每个通道只能出现一次")
    unused = sorted(set(providers) - set(order))
    if unused:
        # 配置了却没排进顺序的通道不会被调用;不提醒的话,看 /healthz 会误以为它在值班。
        logger.warning("这些通道配置了但没排进 provider_order,不会被调用: %s", ", ".join(unused))
    # 四审中-1 + 老莫裁定「多给一次机会」:「远端超时 + 0.5 秒余量 ≥ 总预算」
    # 的远端不会报废,而是每次都以缩短的超时(预算减 0.5 秒)尝试;但这不一定
    # 是配的人想要的,启动时提醒一声。
    budget = cfg.remote_chain_budget_seconds
    if budget > 0:
        for name in order:
            provider = providers[name]
            if getattr(provider, "kind", "remote") == "local":
                continue  # 本地兜底不受预算管
            timeout = getattr(provider, "timeout", None)
            if timeout is not None and timeout + 0.5 >= budget:
                logger.warning(
                    "远端 %s 的超时 %s 秒(+0.5 秒余量)不小于远端链总预算 %s 秒:"
                    "它每次都会以缩短的超时(最多 %.1f 秒)尝试。确认这符合预期;"
                    "调大 REMOTE_CHAIN_BUDGET_SECONDS 或调小该远端的 timeout_seconds "
                    "可获得完整超时",
                    name,
                    timeout,
                    budget,
                    budget - 0.5,
                )
    service = EmbedService(
        [providers[name] for name in order],
        cooldown_seconds=cfg.provider_cooldown_seconds,
        remote_chain_budget_seconds=cfg.remote_chain_budget_seconds,
    )
    return service, providers


service, provider_table = build_service(settings)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # 配置了预加载就在启动时把本地模型拉起来,首次请求无冷启动;
    # 加载失败不挡启动——熔断后请求自动走远端。
    if settings.preload_local and "local" in service.provider_names:
        local = provider_table["local"]
        assert isinstance(local, LocalProvider)
        try:
            local.warmup()
            logger.info("本地模型已预加载: %s", settings.local_model)
        except Exception as exc:
            logger.warning("本地模型预加载失败(已熔断,请求将走远端): %s", exc)
    yield
    for provider in provider_table.values():
        if isinstance(provider, RemoteProvider):
            provider.close()
        elif hasattr(provider, "shutdown"):
            provider.shutdown()


app = FastAPI(title="MomoYu-Embedding", version="0.1.0", lifespan=lifespan)


# --- 请求/响应模型(OpenAI /v1/embeddings 兼容) ---


class EmbeddingsRequest(BaseModel):
    # OpenAI 格式里 model 必填;这里接受但忽略——用哪个模型由服务配置决定,
    # 保证本地/远端切换时调用方无需改动。
    model: str | None = None
    input: str | list[str]

    @field_validator("input")
    @classmethod
    def _flatten(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [value]
        if not value:
            raise ValueError("input 不能为空列表")
        return value


class EmbeddingObject(BaseModel):
    object: str = "embedding"
    index: int
    embedding: list[float]


class Usage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingsResponse(BaseModel):
    object: str = "list"
    model: str
    data: list[EmbeddingObject]
    usage: Usage


def _estimate_tokens(texts: list[str]) -> int:
    # 本地推理拿不到精确 token 数,按中文为主的粗略比例估算,仅作参考。
    return max(1, sum(len(t) for t in texts) // 2)


@app.post("/v1/embeddings", response_model=EmbeddingsResponse)
def embeddings(req: EmbeddingsRequest) -> EmbeddingsResponse:
    texts = req.input
    try:
        vectors, channel = service.embed(texts)
    except RuntimeError as exc:
        logger.error("嵌入失败(input %s 条): %s", len(texts), exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    model_name = (
        provider_table[channel].model
        if channel in provider_table
        else "unknown"
    )
    tokens = _estimate_tokens(texts)
    return EmbeddingsResponse(
        model=model_name,
        data=[
            EmbeddingObject(index=i, embedding=vector)
            for i, vector in enumerate(vectors)
        ],
        usage=Usage(prompt_tokens=tokens, total_tokens=tokens),
    )


@app.get("/healthz")
def healthz() -> dict:
    providers = {}
    for name, provider in provider_table.items():
        entry: dict = {
            "kind": "local" if isinstance(provider, LocalProvider) else "remote",
            "available": provider.available(),
            "model": provider.model,
            "in_order": name in service.provider_names,  # 配了但没排进顺序的通道不会被调用
            "cooldown_remaining_sec": round(service.cooldown_remaining(name)),
        }
        if isinstance(provider, LocalProvider):
            entry["loaded"] = provider.is_loaded
        providers[name] = entry
    return {
        "status": "ok",
        "provider_order": service.provider_names,
        "providers": providers,
    }


def run() -> None:
    """`uv run momoyu-embed` 的入口。"""
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
