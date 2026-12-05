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
    """通道的暂时性故障:超时、连接失败、限流(429)、请求超时(408)、服务端
    错误(5xx),以及 200 但响应体不可用(不是 JSON、缺 data、向量值损坏)。

    这类错误等一等可能就好了,上层 EmbedService 会借此让通道冷却一阵子;
    其他异常(比如 4xx 拒收、返回条数不符)不属于此类,不触发冷却。
    """


class EmbedProvider(Protocol):
    name: str
    model: str
    # 通道种类:local 不受远端链总预算约束(它是最后的兜底),remote 受。
    kind: str
    # 这个通道一次尝试最多等多久(秒);服务算远端链总预算要用。缺了这个属性,
    # 服务会按无穷大处理(宁可跳过,不可按零耗时放行)。
    timeout: float

    # 可选能力(鸭子探测,不进协议):类属性声明 accepts_timeout_override = True
    # 的通道,embed 额外接受 keyword 参数 timeout_override(秒),表示这一次
    # 尝试最多等多久——远端链总预算不够整档超时时,服务靠它「多给一次机会」。
    # 不声明的通道收不到这个参数,预算不够时照旧被跳过。

    def available(self) -> bool: ...

    def embed(self, texts: list[str]) -> list[EmbedVector]: ...
