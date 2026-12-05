"""嵌入 provider 的统一接口。

provider 只回答两件事:现在能不能干(available),以及把文本变成向量(embed)。
可不可用是快速判断(没配 key、已熔断);embed 内部的失败抛异常,由上层
EmbedService 决定是否降级到下一个通道。
"""

from __future__ import annotations

from typing import Protocol

# 一条文本对应的向量(bge-m3 为 1024 维)
EmbedVector = list[float]


class TransientEmbedError(RuntimeError):
    """通道的暂时性故障:超时、连接失败、限流(429)、服务端错误(5xx)。

    这类错误等一等可能就好了,上层 EmbedService 会借此让通道冷却一阵子;
    其他异常(比如 4xx 拒收、返回条数不符)不属于此类,不触发冷却。
    """


class EmbedProvider(Protocol):
    name: str
    model: str

    def available(self) -> bool: ...

    def embed(self, texts: list[str]) -> list[EmbedVector]: ...
