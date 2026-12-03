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


def build_service(cfg: Settings) -> tuple[EmbedService, dict[str, LocalProvider | RemoteProvider]]:
    """按配置的通道顺序组装服务,返回服务和供 /healthz 查看的 provider 表。"""
    providers: dict[str, LocalProvider | RemoteProvider] = {
        "local": LocalProvider(cfg.local_model),
        "remote": RemoteProvider(
            base_url=cfg.remote_base_url,
            api_key=cfg.remote_api_key,
            model=cfg.remote_model,
            timeout_seconds=cfg.remote_timeout_seconds,
        ),
    }
    order = [name.strip() for name in cfg.provider_order.split(",") if name.strip()]
    unknown = [name for name in order if name not in providers]
    if unknown:
        raise ValueError(f"provider_order 里出现了未知的通道名: {unknown},可选 local/remote")
    return EmbedService([providers[name] for name in order]), providers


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
    remote = provider_table["remote"]
    if isinstance(remote, RemoteProvider):
        remote.close()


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
    local = provider_table["local"]
    remote = provider_table["remote"]
    return {
        "status": "ok",
        "provider_order": service.provider_names,
        "providers": {
            "local": {
                "available": local.available(),
                "loaded": local.is_loaded,
                "model": local.model,
            },
            "remote": {
                "available": remote.available(),
                "model": remote.model,
            },
        },
    }


def run() -> None:
    """`uv run momoyu-embed` 的入口。"""
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
