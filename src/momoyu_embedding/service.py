"""服务层:按配置的通道顺序逐个尝试,失败自动降级。

调用方(MomoYu-Soul 等)只看到一套接口,不用关心后面是本地模型还是远端 API。
所有通道的输出统一做 L2 归一化,本地和远端的向量可以互换使用。

失败冷却:某通道发生暂时性故障(超时、连接失败、限流、5xx)后的一小段时间里,
后续请求直接跳过它——免得远端挂掉时每个请求都先白等一次超时才落到兜底。
4xx 拒收这类「等也没用」的错误不触发冷却;冷却过后第一次成功即解除。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import numpy as np

from momoyu_embedding.providers.base import EmbedProvider, EmbedVector, TransientEmbedError

logger = logging.getLogger("momoyu_embedding.service")


def normalize(vectors: list[EmbedVector]) -> list[EmbedVector]:
    """逐行 L2 归一化。幂等:已归一化的向量再归一化一次结果不变。"""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0  # 防止全零向量除零
    return (arr / norms).tolist()


class EmbedService:
    def __init__(
        self,
        providers: list[EmbedProvider],
        cooldown_seconds: float = 0.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not providers:
            raise ValueError("至少要配置一个 provider")
        self._providers = providers
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock or time.monotonic
        # 通道名 -> 冷却截止时刻(monotonic);只在 cooldown_seconds > 0 时维护。
        self._cooldown_until: dict[str, float] = {}

    @property
    def provider_names(self) -> list[str]:
        return [p.name for p in self._providers]

    def cooldown_remaining(self, name: str) -> float:
        """该通道冷却还剩多少秒;0 表示没在冷却(供 /healthz 和测试查看)。"""
        until = self._cooldown_until.get(name)
        if until is None:
            return 0.0
        return max(0.0, until - self._clock())

    def embed(self, texts: list[str]) -> tuple[list[EmbedVector], str]:
        """返回 (向量列表, 实际使用的通道名)。

        通道按配置顺序尝试:当前通道不可用或在冷却就跳过,调用失败也切下一个;
        全部失败时抛 RuntimeError,附带每个通道的失败原因。
        """
        errors: list[str] = []
        for provider in self._providers:
            if not provider.available():
                errors.append(f"{provider.name}: 不可用(未配置或已熔断)")
                continue
            remaining = self.cooldown_remaining(provider.name)
            if remaining > 0.0:
                errors.append(f"{provider.name}: 失败冷却中,还剩 {remaining:.0f} 秒")
                continue
            try:
                vectors = provider.embed(texts)
                if len(vectors) != len(texts):
                    raise RuntimeError(
                        f"通道 {provider.name} 返回 {len(vectors)} 条向量,与输入 {len(texts)} 条不符"
                    )
                self._cooldown_until.pop(provider.name, None)  # 成功即解除冷却
                return normalize(vectors), provider.name
            except Exception as exc:
                # 只有暂时性故障才值得冷却;4xx 拒收、条数不符这类问题等也没有用。
                if self._cooldown_seconds > 0 and isinstance(exc, TransientEmbedError):
                    self._cooldown_until[provider.name] = self._clock() + self._cooldown_seconds
                errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")
                logger.warning("通道降级: %s", errors[-1])
        raise RuntimeError("所有嵌入通道都失败:\n" + "\n".join(errors))
