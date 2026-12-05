"""服务层:按配置的通道顺序逐个尝试,失败自动降级。

调用方(MomoYu-Soul 等)只看到一套接口,不用关心后面是本地模型还是远端 API。
所有通道的输出统一做 L2 归一化,本地和远端的向量可以互换使用。

失败冷却:某通道发生暂时性故障(超时、连接失败、限流、5xx)后的一小段时间里,
后续请求直接跳过它——免得远端挂掉时每个请求都先白等一次超时才落到兜底。
4xx 拒收这类「等也没用」的错误不触发冷却;冷却过后第一次成功即解除。

远端链总预算:一条请求里所有远端通道合计最多等这么多秒(本地兜底不受限)。
远端数量再怎么加,「远端挂了落本地」的耗时在常见故障(超时、连接失败)下
有上界,不会顶穿调用方的预算;预算只在开试前看一眼,管不住开试后的慢响应。
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

import numpy as np

from momoyu_embedding.providers.base import EmbedProvider, EmbedVector, TransientEmbedError

logger = logging.getLogger("momoyu_embedding.service")


def normalize(vectors: list[EmbedVector]) -> list[EmbedVector]:
    """逐行 L2 归一化。幂等:已归一化的向量再归一化一次结果不变。

    超出 float32 的值会在转换和除法时变成 Inf/NaN,这是被服务层有限性检查
    兜住的正常路径,溢出告警在这里静掉。
    """
    with np.errstate(over="ignore", invalid="ignore"):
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
        remote_chain_budget_seconds: float = 0.0,
    ) -> None:
        if not providers:
            raise ValueError("至少要配置一个 provider")
        self._providers = providers
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock or time.monotonic
        # 通道名 -> 冷却截止时刻(monotonic);只在 cooldown_seconds > 0 时维护。
        self._cooldown_until: dict[str, float] = {}
        # 远端链总预算(秒);0 = 关闭,逐个远端试到底不看表。
        self._chain_budget = remote_chain_budget_seconds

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
        远端链预算不够等整档超时,支持缩短超时的通道会用剩余预算再试一次,
        其余跳过。全部失败时抛 RuntimeError,附带每个通道的失败原因。
        """
        errors: list[str] = []
        # 总预算从第一个通道开试前起表,一条请求一份额度。
        chain_deadline = (
            self._clock() + self._chain_budget if self._chain_budget > 0 else None
        )
        for provider in self._providers:
            if not provider.available():
                errors.append(f"{provider.name}: 不可用(未配置或已熔断)")
                continue
            remaining = self.cooldown_remaining(provider.name)
            if remaining > 0.0:
                errors.append(f"{provider.name}: 失败冷却中,还剩 {remaining:.0f} 秒")
                continue
            # 远端链总预算:剩的时间不够这个远端的超时上限(加 0.5 秒余量给
            # 建连和解析)时,按老莫 2026-12-05 的裁定「多给一次机会」——把
            # 剩余预算当作这次尝试的超时继续试(只有声明 accepts_timeout_override
            # 的通道支持单次缩短超时);不支持的照旧跳过。本地兜底不受预算管。
            # timeout 属性缺失按无穷大处理(保守方向:宁可跳过,不可按零耗时放行)。
            attempt_kwargs: dict = {}
            if chain_deadline is not None and getattr(provider, "kind", "remote") != "local":
                budget_left = chain_deadline - self._clock()
                provider_timeout = getattr(provider, "timeout", math.inf)
                if budget_left < provider_timeout + 0.5:
                    shortened = budget_left - 0.5
                    if getattr(provider, "accepts_timeout_override", False) and shortened > 0:
                        attempt_kwargs["timeout_override"] = shortened
                    else:
                        errors.append(
                            f"{provider.name}: 远端链总预算只剩 {budget_left:.1f} 秒,"
                            f"不够它的超时上限 {provider_timeout:.0f} 秒,跳过"
                        )
                        logger.warning("通道 %s 因远端链总预算被跳过: %s", provider.name, errors[-1])
                        continue
            try:
                vectors = provider.embed(texts, **attempt_kwargs)
                if len(vectors) != len(texts):
                    raise RuntimeError(
                        f"通道 {provider.name} 返回 {len(vectors)} 条向量,与输入 {len(texts)} 条不符"
                    )
                normalized = normalize(vectors)
                # 归一化后再查一遍有限性:超大值(超出 float32)会在归一化时变成
                # NaN/Inf。这一道兜住所有通道(含本地)的所有坏值,坏向量不能交给调用方。
                if not np.all(np.isfinite(np.asarray(normalized, dtype=np.float32))):
                    raise TransientEmbedError(
                        f"通道 {provider.name} 返回的向量含非有限值(数值溢出或坏数据)"
                    )
                self._cooldown_until.pop(provider.name, None)  # 成功即解除冷却
                return normalized, provider.name
            except Exception as exc:
                # 只有暂时性故障才值得冷却;4xx 拒收、条数不符这类问题等也没有用。
                if self._cooldown_seconds > 0 and isinstance(exc, TransientEmbedError):
                    self._cooldown_until[provider.name] = self._clock() + self._cooldown_seconds
                errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")
                logger.warning("通道降级: %s", errors[-1])
        raise RuntimeError("所有嵌入通道都失败:\n" + "\n".join(errors))
