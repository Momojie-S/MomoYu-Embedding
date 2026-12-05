"""LocalProvider 懒加载与空闲卸载的单元测试。

用替身模型替换 _build_model,不加载真的 2.5GB 权重,秒级完成。
"""

from __future__ import annotations

import threading
import time

import numpy as np

from momoyu_embedding.providers.local import LocalProvider


class DummyModel:
    """替身 encode:记录调用,返回非归一化假向量。"""

    def __init__(self) -> None:
        self.encode_calls: list[list[str]] = []

    def encode(self, texts: list[str], **_: object) -> np.ndarray:
        self.encode_calls.append(list(texts))
        return np.asarray([[3.0, 4.0]] * len(texts))


def make_provider(idle_unload_seconds: int = 0) -> LocalProvider:
    provider = LocalProvider("BAAI/bge-m3", idle_unload_seconds=idle_unload_seconds)
    provider._build_model = lambda: DummyModel()  # type: ignore[method-assign]
    return provider


def age_last_used(provider: LocalProvider, seconds: float) -> None:
    """把"最近使用"拨回过去,伪造空闲了很久的状态。"""
    provider._last_used = time.monotonic() - seconds


def test_lazy_load_only_on_first_embed() -> None:
    provider = make_provider()
    assert provider.is_loaded is False

    provider.embed(["你好"])

    assert provider.is_loaded is True


def test_idle_unload_frees_model() -> None:
    provider = make_provider(idle_unload_seconds=1800)
    provider.embed(["你好"])
    assert provider.is_loaded is True

    age_last_used(provider, seconds=9999)

    assert provider.unload_now() is True
    assert provider.is_loaded is False


def test_unload_skipped_when_recently_used() -> None:
    provider = make_provider(idle_unload_seconds=1800)
    provider.embed(["你好"])  # 刚用过

    assert provider.unload_now() is False
    assert provider.is_loaded is True


def test_unload_skipped_while_request_in_flight() -> None:
    provider = make_provider(idle_unload_seconds=1800)
    provider.embed(["你好"])
    age_last_used(provider, seconds=9999)
    provider._busy = 1  # 伪造有一条请求正在用模型

    assert provider.unload_now() is False
    assert provider.is_loaded is True

    provider._busy = 0
    assert provider.unload_now() is True


def test_model_reloads_after_unload() -> None:
    provider = make_provider(idle_unload_seconds=1800)
    provider.embed(["第一次"])
    age_last_used(provider, seconds=9999)
    provider.unload_now()

    vectors = provider.embed(["第二次"])

    assert provider.is_loaded is True
    assert len(vectors) == 1
    # 替身被调用了两次(两次独立加载)
    assert provider._st_model is not None
    assert provider._st_model.encode_calls == [["第二次"]]  # type: ignore[union-attr]


def test_unload_disabled_keeps_model() -> None:
    provider = make_provider(idle_unload_seconds=0)
    provider.embed(["你好"])
    age_last_used(provider, seconds=999999)

    assert provider.unload_now() is False
    assert provider.is_loaded is True


def test_background_thread_only_when_enabled() -> None:
    def count_unload_threads() -> int:
        return sum(1 for t in threading.enumerate() if t.name == "local-idle-unload")

    before = count_unload_threads()
    enabled = make_provider(idle_unload_seconds=1800)
    assert count_unload_threads() == before + 1

    disabled = make_provider(idle_unload_seconds=0)
    assert count_unload_threads() == before + 1  # 关闭卸载时不新增线程


def test_load_error_breaker_unaffected_by_unload() -> None:
    provider = LocalProvider("BAAI/bge-m3", idle_unload_seconds=1800)

    def broken_build() -> DummyModel:
        raise RuntimeError("权重文件缺失")

    provider._build_model = broken_build  # type: ignore[method-assign]
    try:
        provider.embed(["你好"])
        raise AssertionError("加载失败应当抛出异常")
    except RuntimeError:
        pass

    assert provider.available() is False  # 熔断:不再重试加载
    assert provider.unload_now() is False  # 没有模型可卸载,也不影响熔断状态
