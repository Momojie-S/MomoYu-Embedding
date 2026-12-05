"""LocalProvider 懒加载与空闲卸载的单元测试。

用替身模型替换 _build_model,不加载真的 2.5GB 权重,秒级完成。
替身带自引用环,模拟 sentence-transformers 模型对象的引用环——
没有这一环,「卸载后真的释放内存」的测试会假通过。
"""

from __future__ import annotations

import gc
import threading
import time
import weakref

import numpy as np
import pytest

from momoyu_embedding.providers.base import TransientEmbedError
from momoyu_embedding.providers.local import LocalProvider, unload_check_interval


class DummyModel:
    """替身 encode:记录调用,返回非归一化假向量;自带引用环。"""

    def __init__(self) -> None:
        self.encode_calls: list[list[str]] = []
        self.self_ref = None
        self.self_ref = self  # 引用环:只丢引用不会回收,必须跑 gc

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


def test_embed_refreshes_last_used() -> None:
    provider = make_provider()
    provider._last_used = time.monotonic() - 9999  # 伪造很久没用过

    provider.embed(["你好"])

    assert provider._last_used is not None
    assert time.monotonic() - provider._last_used < 5  # 刚刚被刷新


def test_provider_is_busy_while_building_model() -> None:
    provider = LocalProvider("BAAI/bge-m3")
    observed: list[int] = []

    def recording_build() -> DummyModel:
        observed.append(provider._busy)  # 加载期间应处于"在飞"状态
        return DummyModel()

    provider._build_model = recording_build  # type: ignore[method-assign]

    provider.embed(["你好"])

    assert observed == [1]
    assert provider._busy == 0  # 结束后归零


def test_idle_unload_really_frees_memory() -> None:
    provider = make_provider(idle_unload_seconds=1800)
    provider.embed(["你好"])
    wr = weakref.ref(provider._st_model)
    age_last_used(provider, seconds=9999)
    # 先跑一轮完整回收,把替身推进老年代:实现的 gc.collect 必须是全代的
    # 才收得掉它,「只收新生代」的假释放变异会被抓住(三审 L1)。
    gc.collect()

    # 禁掉自动垃圾回收:断言能否通过完全取决于实现自己的 gc.collect,
    # 否则解释器恰好跑了一轮回收会把没实现释放的变异放过(复审 H1)。
    gc.disable()
    try:
        assert provider.unload_now() is True
        assert provider.is_loaded is False
    finally:
        gc.enable()
    assert wr() is None  # 模型对象真的没了,内存才算是释放了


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

    enabled.shutdown()
    assert enabled._unload_stop.is_set()


def test_check_interval_bounds() -> None:
    assert unload_check_interval(10) == 5.0  # 不快于 5 秒
    assert unload_check_interval(1800) == 60.0  # 不超过一分钟
    assert unload_check_interval(200) == 50.0  # 中间区间取阈值的四分之一


def test_unload_race_with_concurrent_embeds_is_safe() -> None:
    provider = make_provider(idle_unload_seconds=1800)
    provider.embed(["init"])
    errors: list[Exception] = []

    def worker() -> None:
        for i in range(80):
            try:
                provider.embed([f"t{i}"])
            except Exception as exc:  # 在飞请求被卸载打断也算失败
                errors.append(exc)

    def unloader() -> None:
        for _ in range(40):
            provider._last_used = time.monotonic() - 99999  # 持续制造"该卸载"条件
            provider.unload_now()
            time.sleep(0)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    threads.append(threading.Thread(target=unloader))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []  # 在飞的请求一个都不该被打断
    provider.embed(["final"])  # 打完收工还能正常服务


def test_first_load_failure_breaks_permanently() -> None:
    provider = LocalProvider("BAAI/bge-m3")

    def broken_build() -> DummyModel:
        raise RuntimeError("权重文件缺失")

    provider._build_model = broken_build  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        provider.embed(["你好"])

    assert provider.available() is False  # 首次失败:熔断到进程重启
    assert provider.unload_now() is False  # 没有模型可卸载,也不影响熔断状态


def test_reload_failure_is_transient_not_permanent() -> None:
    provider = make_provider(idle_unload_seconds=1800)
    provider.embed(["你好"])  # 第一次加载成功

    def broken_build() -> DummyModel:
        raise RuntimeError("权重文件被占用")

    provider._build_model = broken_build  # type: ignore[method-assign]
    age_last_used(provider, seconds=9999)
    provider.unload_now()

    with pytest.raises(TransientEmbedError):  # 重新加载失败:暂时性错误,上层会冷却
        provider.embed(["再次"])

    assert provider.available() is True  # 没有被永久熔断,之后还能重试


def test_reload_success_recovers_service() -> None:
    provider = make_provider(idle_unload_seconds=1800)
    provider.embed(["你好"])
    age_last_used(provider, seconds=9999)
    provider.unload_now()

    vectors = provider.embed(["卸载后重载"])

    assert len(vectors) == 1
