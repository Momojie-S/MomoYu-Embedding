"""服务层:按配置的通道顺序逐个尝试,失败自动降级。

调用方(MomoYu-Soul 等)只看到一套接口,不用关心后面是本地模型还是远端 API。
所有通道的输出统一做 L2 归一化,本地和远端的向量可以互换使用。
"""

from __future__ import annotations

import numpy as np

from momoyu_embedding.providers.base import EmbedProvider, EmbedVector


def normalize(vectors: list[EmbedVector]) -> list[EmbedVector]:
    """逐行 L2 归一化。幂等:已归一化的向量再归一化一次结果不变。"""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0  # 防止全零向量除零
    return (arr / norms).tolist()


class EmbedService:
    def __init__(self, providers: list[EmbedProvider]) -> None:
        if not providers:
            raise ValueError("至少要配置一个 provider")
        self._providers = providers

    @property
    def provider_names(self) -> list[str]:
        return [p.name for p in self._providers]

    def embed(self, texts: list[str]) -> tuple[list[EmbedVector], str]:
        """返回 (向量列表, 实际使用的通道名)。

        通道按配置顺序尝试:当前通道不可用就跳过,调用失败也切下一个;
        全部失败时抛 RuntimeError,附带每个通道的失败原因。
        """
        errors: list[str] = []
        for provider in self._providers:
            if not provider.available():
                errors.append(f"{provider.name}: 不可用(未配置或已熔断)")
                continue
            try:
                vectors = provider.embed(texts)
                if len(vectors) != len(texts):
                    raise RuntimeError(
                        f"通道 {provider.name} 返回 {len(vectors)} 条向量,与输入 {len(texts)} 条不符"
                    )
                return normalize(vectors), provider.name
            except Exception as exc:
                errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")
        raise RuntimeError("所有嵌入通道都失败:\n" + "\n".join(errors))
