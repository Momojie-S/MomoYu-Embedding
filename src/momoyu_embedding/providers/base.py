"""嵌入 provider 的统一接口。

provider 只回答两件事:现在能不能干(available),以及把文本变成向量(embed)。
可不可用是快速判断(没配 key、已熔断);embed 内部的失败抛异常,由上层
EmbedService 决定是否降级到下一个通道。
"""

from __future__ import annotations

from typing import Protocol

# 一条文本对应的向量(bge-m3 为 1024 维)
EmbedVector = list[float]


class EmbedProvider(Protocol):
    name: str
    model: str

    def available(self) -> bool: ...

    def embed(self, texts: list[str]) -> list[EmbedVector]: ...
