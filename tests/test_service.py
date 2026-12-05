"""EmbedService 降级与冷却逻辑的单元测试。

不加载真模型,用假 provider 验证通道切换、冷却跳过、归一化输出。
FakeProvider 用 attempts 记录「被尝试了几次」(在抛错之前就加一),
这样「冷却中被跳过」的断言才不会假通过。
"""

from __future__ import annotations

import numpy as np
import pytest

from momoyu_embedding.providers.base import TransientEmbedError
from momoyu_embedding.service import EmbedService, normalize


class FakeProvider:
    """可编排成败的假 provider。

    error 抛出时 attempts 也会 +1——先计数再抛错,尝试过就是尝试过。
    """

    def __init__(self, name: str, *, available: bool = True, error: Exception | None = None) -> None:
        self.name = name
        self._available = available
        self._error = error
        self.attempts = 0
        self.calls: list[list[str]] = []

    def available(self) -> bool:
        return self._available

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.attempts += 1
        if self._error is not None:
            raise self._error
        self.calls.append(texts)
        # 返回非归一化的假向量(模长不是 1),以验证服务层做了归一化
        return [[3.0, 4.0] for _ in texts]


def test_primary_success_short_circuits() -> None:
    primary = FakeProvider("local")
    secondary = FakeProvider("remote")
    service = EmbedService([primary, secondary])

    vectors, channel = service.embed(["你好"])

    assert channel == "local"
    assert primary.calls == [["你好"]]
    assert secondary.attempts == 0  # 主通道成功,兜底不应被调用


def test_fallback_when_primary_fails() -> None:
    primary = FakeProvider("local", error=RuntimeError("模型炸了"))
    secondary = FakeProvider("remote")
    service = EmbedService([primary, secondary])

    vectors, channel = service.embed(["你好", "世界"])

    assert channel == "remote"
    assert len(vectors) == 2


def test_unavailable_provider_is_skipped_without_call() -> None:
    primary = FakeProvider("local", available=False)  # 比如远端没配 key
    secondary = FakeProvider("remote")
    service = EmbedService([primary, secondary])

    _, channel = service.embed(["你好"])

    assert channel == "remote"
    assert primary.attempts == 0


def test_all_fail_raises_with_reasons() -> None:
    service = EmbedService(
        [
            FakeProvider("local", error=RuntimeError("a")),
            FakeProvider("remote", available=False),
        ]
    )

    with pytest.raises(RuntimeError) as exc_info:
        service.embed(["你好"])

    message = str(exc_info.value)
    assert "local" in message and "a" in message
    assert "remote" in message  # 跳过的通道也要写明原因


def test_output_is_l2_normalized() -> None:
    service = EmbedService([FakeProvider("local")])

    vectors, _ = service.embed(["你好"])

    norm = np.linalg.norm(np.asarray(vectors[0]))
    assert norm == pytest.approx(1.0)


def test_length_mismatch_is_treated_as_failure() -> None:
    class WrongLengthProvider(FakeProvider):
        def embed(self, texts: list[str]) -> list[list[float]]:
            self.attempts += 1
            return [[3.0, 4.0]]  # 输入两条只返回一条

    service = EmbedService(
        [
            WrongLengthProvider("bad"),
            FakeProvider("remote"),
        ]
    )

    _, channel = service.embed(["一", "二"])

    assert channel == "remote"


def test_normalize_is_idempotent_and_safe_for_zero_vector() -> None:
    once = normalize([[0.0, 0.0]])  # 全零向量不应除零爆炸
    assert once == [[0.0, 0.0]]

    twice = normalize(normalize([[3.0, 4.0]]))
    assert twice == normalize([[3.0, 4.0]])


def test_order_respected_across_three_providers() -> None:
    first = FakeProvider("remote-a")
    second = FakeProvider("remote-b")
    third = FakeProvider("local")
    service = EmbedService([first, second, third])

    _, channel = service.embed(["你好"])

    assert channel == "remote-a"
    assert second.attempts == 0 and third.attempts == 0


def test_transient_failure_cools_provider_down_then_recovers() -> None:
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    flaky = FakeProvider("remote-a", error=TransientEmbedError("503"))
    stable = FakeProvider("local")
    service = EmbedService([flaky, stable], cooldown_seconds=60, clock=clock)

    _, channel = service.embed(["一"])
    assert channel == "local"
    assert flaky.attempts == 1  # 试过了,失败
    assert service.cooldown_remaining("remote-a") == pytest.approx(60.0)

    # 冷却期内直接跳过 flaky,连试都不试
    state["now"] = 30.0
    _, channel = service.embed(["二"])
    assert channel == "local"
    assert flaky.attempts == 1  # 没有再被尝试
    assert service.cooldown_remaining("remote-a") == pytest.approx(30.0)

    # 冷却过后重新尝试;恢复了就正常服务,冷却记录也被清掉
    flaky._error = None
    state["now"] = 61.0
    _, channel = service.embed(["三"])
    assert channel == "remote-a"
    assert flaky.attempts == 2
    assert service.cooldown_remaining("remote-a") == 0.0


def test_non_transient_failure_does_not_cooldown() -> None:
    # 4xx 拒收这类「等也没用」的错误不该触发冷却:下一条正常输入还要能走这个通道
    rejecting = FakeProvider("remote-a", error=RuntimeError("HTTP 400: input too long"))
    stable = FakeProvider("local")
    service = EmbedService([rejecting, stable], cooldown_seconds=60, clock=lambda: 100.0)

    service.embed(["一"])
    service.embed(["二"])

    assert rejecting.attempts == 2  # 每个请求都仍然先试它
    assert service.cooldown_remaining("remote-a") == 0.0


def test_cooldown_disabled_retries_every_request() -> None:
    flaky = FakeProvider("remote-a", error=TransientEmbedError("503"))
    stable = FakeProvider("local")
    service = EmbedService([flaky, stable])  # 默认 cooldown_seconds=0

    service.embed(["一"])
    service.embed(["二"])

    # 没有冷却,失败通道每个请求都会被重新尝试
    assert flaky.attempts == 2
    assert stable.calls == [["一"], ["二"]]


def test_cooldown_reason_shown_when_all_fail() -> None:
    state = {"now": 0.0}
    service = EmbedService(
        [
            FakeProvider("remote-a", error=TransientEmbedError("a")),
            FakeProvider("remote-b", available=False),
        ],
        cooldown_seconds=60,
        clock=lambda: state["now"],
    )
    with pytest.raises(RuntimeError):
        service.embed(["一"])

    # 第二次调用:remote-a 在冷却中,remote-b 不可用,失败原因要写清楚
    state["now"] = 10.0
    with pytest.raises(RuntimeError) as exc_info:
        service.embed(["二"])

    assert "冷却" in str(exc_info.value)
    assert "remote-b" in str(exc_info.value)
