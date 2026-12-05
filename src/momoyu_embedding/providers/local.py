"""本地通道:sentence-transformers 加载原版权重,CPU 推理。

选择原版 HuggingFace 权重而非 GGUF 等转换格式,是为了和远端(云端跑的也是
原版 bge-m3)保持同一实现——这是双端向量互通的根基。

模型懒加载:不调用就不付出导入与加载的代价;空闲超过阈值后自动卸载,
把约 2.5GB 内存还给系统,下次调用再重新加载。
"""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from momoyu_embedding.providers.base import EmbedVector, TransientEmbedError


def unload_check_interval(idle_seconds: int) -> float:
    """后台卸载线程的检查周期:阈值越长查得越疏,但不超过一分钟,也不快于 5 秒。"""
    return max(5.0, min(60.0, idle_seconds / 4))


class LocalProvider:
    name = "local"
    kind = "local"  # 服务靠它区分「本地兜底不受远端链总预算管」

    def __init__(self, model: str, idle_unload_seconds: int = 0) -> None:
        self.model = model
        self._st_model = None  # SentenceTransformer 实例,懒加载
        # 加载失败就熔断:之后 available() 返回 False,直到进程重启。
        # 避免每次请求都重新尝试一次注定失败的加载(比如权重文件缺失)。
        self._load_error: str | None = None
        # 是否成功加载过:区分「首次加载失败(熔断)」和「卸载后重新加载失败(冷却重试)」。
        self._loaded_once = False
        self._lock = threading.Lock()
        # 空闲卸载:embed 结束时刷新 _last_used;_busy 统计在飞请求,
        # 卸载只发生在没有任何请求用着模型的时候。
        self._idle_seconds = idle_unload_seconds
        self._last_used: float | None = None
        self._busy = 0
        self._unload_stop = threading.Event()
        if idle_unload_seconds > 0:
            threading.Thread(
                target=self._unload_loop,
                name="local-idle-unload",
                daemon=True,
            ).start()

    @property
    def is_loaded(self) -> bool:
        return self._st_model is not None

    def available(self) -> bool:
        return self._load_error is None

    def _build_model(self):  # noqa: ANN202 - SentenceTransformer 类型延后加载
        # 独立成方法是为了让测试能换成替身,不真的加载 2.5GB 权重。
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model, device="cpu")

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
                    self._st_model = self._build_model()
                    self._loaded_once = True
                except Exception as exc:
                    if self._loaded_once:
                        # 卸载后的重新加载失败不当永久熔断:抛暂时性错误让上层
                        # 冷却重试,过几分钟权重文件的问题(比如被杀毒软件占用)
                        # 可能自己就好了。首次加载失败才值得熔断到重启为止。
                        raise TransientEmbedError(f"本地模型重新加载失败: {exc}") from exc
                    self._load_error = f"{type(exc).__name__}: {exc}"
                    raise
        return self._st_model

    def warmup(self) -> None:
        """预加载模型,消掉首次请求的冷启动(preload_local=True 时用)。"""
        with self._track_usage():
            self._ensure_model()

    def embed(self, texts: list[str]) -> list[EmbedVector]:
        with self._track_usage():
            st_model = self._ensure_model()
            vectors = st_model.encode(
                texts,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return vectors.tolist()

    def shutdown(self) -> None:
        """停掉后台卸载线程(礼貌收尾;daemon 线程本来也会随进程退出)。"""
        self._unload_stop.set()

    def unload_now(self) -> bool:
        """立刻尝试按空闲条件卸载。返回是否真的卸载了(测试和运维用)。"""
        if self._idle_seconds <= 0 or self._busy > 0 or self._st_model is None:
            return False
        if self._last_used is None:
            return False
        if time.monotonic() - self._last_used < self._idle_seconds:
            return False
        with self._lock:
            # 双检查:等锁期间可能刚有请求进来用上了模型。
            if self._st_model is None or self._busy > 0:
                return False
            if self._last_used is not None and time.monotonic() - self._last_used < self._idle_seconds:
                return False
            self._st_model = None
        # 模型对象内部有引用环(sentence-transformers 自带),只丢引用的话
        # 内存要等完整的垃圾回收才还,而那可能很久都不发生——这里主动收一次。
        gc.collect()
        return True

    def _unload_loop(self) -> None:
        while not self._unload_stop.wait(unload_check_interval(self._idle_seconds)):
            try:
                self._maybe_unload()
            except Exception:
                pass  # 卸载只是内存优化,失败不该弄垮后台线程

    def _maybe_unload(self) -> bool:
        return self.unload_now()

    @contextmanager
    def _track_usage(self) -> Iterator[None]:
        # 计数的加减依赖解释器的全局锁保证原子;换自由线程版的 Python 时要补锁。
        self._busy += 1
        try:
            yield
        finally:
            # 先刷新"最近用过"再放行在飞计数,卸载检查看到的总是新时间。
            self._last_used = time.monotonic()
            self._busy -= 1
