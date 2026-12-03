"""本地通道:sentence-transformers 加载原版权重,CPU 推理。

选择原版 HuggingFace 权重而非 GGUF 等转换格式,是为了和远端(硅基流动
跑的也是原版 bge-m3)保持同一实现——这是双端向量互通的根基。
"""

from __future__ import annotations

import threading

from momoyu_embedding.providers.base import EmbedVector


class LocalProvider:
    name = "local"

    def __init__(self, model: str) -> None:
        self.model = model
        self._st_model = None  # SentenceTransformer 实例,懒加载
        # 加载失败就熔断:之后 available() 返回 False,直到进程重启。
        # 避免每次请求都重新尝试一次注定失败的加载(比如权重文件缺失)。
        self._load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._st_model is not None

    def available(self) -> bool:
        return self._load_error is None

    def _ensure_model(self):  # noqa: ANN202 - SentenceTransformer 类型延后加载
        # 懒加载:sentence-transformers 导入慢、模型占 2.5GB 内存,
        # 不调用就不付出这些代价。
        if self._st_model is not None:
            return self._st_model
        if self._load_error is not None:
            raise RuntimeError(f"本地模型此前加载失败,已熔断: {self._load_error}")
        with self._lock:
            if self._st_model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    self._st_model = SentenceTransformer(self.model, device="cpu")
                except Exception as exc:  # 网络失败、权重缺失、内存不足等
                    self._load_error = f"{type(exc).__name__}: {exc}"
                    raise
        return self._st_model

    def warmup(self) -> None:
        """预加载模型,消掉首次请求的冷启动(preload_local=True 时用)。"""
        self._ensure_model()

    def embed(self, texts: list[str]) -> list[EmbedVector]:
        st_model = self._ensure_model()
        vectors = st_model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors.tolist()
