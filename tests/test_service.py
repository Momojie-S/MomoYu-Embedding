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

    def __init__(
        self,
        name: str,
        *,
        available: bool = True,
        error: Exception | None = None,
        kind: str = "remote",
    ) -> None:
        self.name = name
        self._available = available
        self._error = error
        self.kind = kind
        self.timeout = 0.0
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


# --- 远端链总预算(三审 M1) ---


class BudgetConsumingProvider(FakeProvider):
    """embed 时把时钟拨快,模拟一次耗时的尝试(总预算靠时钟算账)。"""

    def __init__(self, name: str, *, cost_seconds: float, **kwargs) -> None:
        super().__init__(name, **kwargs)
        self._cost = cost_seconds
        self._state: dict[str, float] = {"now": 0.0}

    def bind(self, state: dict[str, float]) -> "BudgetConsumingProvider":
        self._state = state
        return self

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.attempts += 1
        self._state["now"] += self._cost
        if self._error is not None:
            raise self._error
        self.calls.append(texts)
        return [[3.0, 4.0] for _ in texts]


def test_chain_budget_skips_remote_that_cannot_finish_in_time() -> None:
    """第一个远端失败耗掉大半预算后,剩下的时间不够第二个远端等超时,直接跳过。"""
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    first = BudgetConsumingProvider(
        "remote-a", cost_seconds=6.0, error=TransientEmbedError("503")
    ).bind(state)
    first.timeout = 5.0
    second = FakeProvider("remote-b")
    second.timeout = 5.0
    local = FakeProvider("local", kind="local")
    service = EmbedService(
        [first, second, local],
        clock=clock,
        remote_chain_budget_seconds=7.0,
    )

    _, channel = service.embed(["你好"])

    assert channel == "local"
    assert first.attempts == 1   # 试过:失败本身耗掉 6 秒
    assert second.attempts == 0  # 剩 1 秒 < 5 + 0.5 开销余量,不开注定超时的一枪


def test_chain_budget_zero_tries_every_remote() -> None:
    """预算 0 = 关闭:远端再慢也逐个试到底(和没有预算时一个行为)。"""
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    first = BudgetConsumingProvider(
        "remote-a", cost_seconds=100.0, error=TransientEmbedError("503")
    ).bind(state)
    second = FakeProvider("remote-b")
    local = FakeProvider("local", kind="local")
    service = EmbedService([first, second, local], clock=clock)  # 默认预算 0

    _, channel = service.embed(["你好"])

    assert channel == "remote-b"
    assert first.attempts == 1 and second.attempts == 1


def test_chain_budget_never_blocks_local_fallback() -> None:
    """预算耗光后本地兜底照样试:它不受远端链总预算管。"""
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    first = BudgetConsumingProvider(
        "remote-a", cost_seconds=6.9, error=TransientEmbedError("503")
    ).bind(state)
    local = FakeProvider("local", kind="local")
    local.timeout = 30.0  # 本地再慢也要试到底
    service = EmbedService([first, local], clock=clock, remote_chain_budget_seconds=7.0)

    _, channel = service.embed(["你好"])

    assert channel == "local"
    assert local.attempts == 1


def test_budget_skip_reason_shown_when_all_fail() -> None:
    """全部走不通时,「因预算跳过」的通道也要写明原因,排查不抓瞎。"""
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    first = BudgetConsumingProvider(
        "remote-a", cost_seconds=6.0, error=TransientEmbedError("503")
    ).bind(state)
    second = FakeProvider("remote-b")
    second.timeout = 5.0
    local = FakeProvider("local", kind="local", available=False)
    service = EmbedService(
        [first, second, local],
        clock=clock,
        cooldown_seconds=0,
        remote_chain_budget_seconds=7.0,
    )

    with pytest.raises(RuntimeError) as exc_info:
        service.embed(["你好"])

    message = str(exc_info.value)
    assert "remote-b" in message and "预算" in message


def test_budget_skip_does_not_record_cooldown() -> None:
    # 四审低-3 交互:因预算被跳过不是故障,不能顺手记冷却;否则下一个预算
    # 充足的请求会误伤这个远端
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    first = BudgetConsumingProvider(
        "remote-a", cost_seconds=6.0, error=RuntimeError("HTTP 400")  # 非暂时性:a 不冷却
    ).bind(state)
    first.timeout = 5.0
    second = FakeProvider("remote-b")
    second.timeout = 5.0
    local = FakeProvider("local", kind="local")
    service = EmbedService(
        [first, second, local],
        cooldown_seconds=60,
        clock=clock,
        remote_chain_budget_seconds=7.0,
    )

    _, channel = service.embed(["一"])  # a 耗 6 秒失败;b 剩 1 秒不够,因预算跳过
    assert channel == "local"
    assert service.cooldown_remaining("remote-b") == 0.0  # 预算跳过不留冷却

    first._available = False  # a 出局,预算给 b 腾出整份
    state["now"] = 7.0
    _, channel = service.embed(["二"])

    assert channel == "remote-b"  # b 照常被尝试(若跳过误记了冷却,这里会落到 local)
    assert second.attempts == 1


def test_chain_budget_attempts_second_remote_when_it_fits() -> None:
    # 四审低-3 正向用例:第一个远端快速失败后预算还够,第二个远端必须被尝试
    # (防「预算消耗过就全跳过」的过度收紧变异)
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    first = BudgetConsumingProvider(
        "remote-a", cost_seconds=1.0, error=TransientEmbedError("503")
    ).bind(state)
    second = FakeProvider("remote-b")
    second.timeout = 5.0
    local = FakeProvider("local", kind="local")
    service = EmbedService(
        [first, second, local],
        clock=clock,
        remote_chain_budget_seconds=7.0,
    )

    _, channel = service.embed(["你好"])

    assert channel == "remote-b"  # 剩 6.0 ≥ 5 + 0.5,第二个远端要被试
    assert second.attempts == 1


def test_chain_budget_skips_when_margin_does_not_fit() -> None:
    # 夹逼 0.5 秒余量的另一侧:剩 5.4 秒 < 5 + 0.5,第二个远端不试
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    first = BudgetConsumingProvider(
        "remote-a", cost_seconds=1.6, error=TransientEmbedError("503")
    ).bind(state)
    second = FakeProvider("remote-b")
    second.timeout = 5.0
    local = FakeProvider("local", kind="local")
    service = EmbedService(
        [first, second, local],
        clock=clock,
        remote_chain_budget_seconds=7.0,
    )

    _, channel = service.embed(["你好"])

    assert channel == "local"
    assert second.attempts == 0


def test_provider_without_timeout_attr_is_skipped_under_budget() -> None:
    # 四审低-2:timeout 属性缺失按无穷大处理(保守方向)——宁可跳过,
    # 不可按零耗时放行绕过预算
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    mystery = FakeProvider("mystery")
    del mystery.timeout  # 模拟没声明 timeout 的第三方通道
    local = FakeProvider("local", kind="local")
    service = EmbedService(
        [mystery, local],
        clock=clock,
        remote_chain_budget_seconds=7.0,
    )

    _, channel = service.embed(["你好"])

    assert channel == "local"
    assert mystery.attempts == 0


def test_overflowing_vectors_are_transient_after_normalize() -> None:
    # 四审低-1a:1e300 在双精度下有限、float32 归一化时溢出成 NaN。
    # 服务层归一化后的有限性检查要把这类坏值挡住并按暂时性故障冷却
    class BigValueProvider(FakeProvider):
        def embed(self, texts: list[str]) -> list[list[float]]:
            self.attempts += 1
            return [[1e300, 1e300] for _ in texts]

    bad = BigValueProvider("remote-a")
    local = FakeProvider("local", kind="local")
    service = EmbedService([bad, local], cooldown_seconds=60)

    _, channel = service.embed(["你好"])

    assert channel == "local"
    assert service.cooldown_remaining("remote-a") > 0  # 坏向量按暂时性故障冷却


# --- 预算不够时「多给一次机会」(四审低-7 裁定,2026-12-05) ---


class OverrideAwareProvider(FakeProvider):
    """声明支持单次缩短超时的替身,记录服务传进来的覆盖值。"""

    accepts_timeout_override = True

    def __init__(self, name: str, **kwargs) -> None:
        super().__init__(name, **kwargs)
        self.received_overrides: list[float | None] = []

    def embed(
        self, texts: list[str], *, timeout_override: float | None = None
    ) -> list[list[float]]:
        self.received_overrides.append(timeout_override)
        return super().embed(texts)


def test_chain_budget_shortens_timeout_for_supported_remote() -> None:
    """预算不够整档超时时,支持缩短超时的远端用剩余预算再试,而不是直接跳过。"""
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    first = BudgetConsumingProvider(
        "remote-a", cost_seconds=6.0, error=TransientEmbedError("503")
    ).bind(state)
    first.timeout = 5.0
    second = OverrideAwareProvider("remote-b")
    second.timeout = 5.0
    local = FakeProvider("local", kind="local")
    service = EmbedService(
        [first, second, local],
        clock=clock,
        remote_chain_budget_seconds=7.0,
    )

    _, channel = service.embed(["你好"])

    assert channel == "remote-b"                # 第二个远端得到了这一次机会
    assert second.received_overrides == [0.5]   # 超时 = 剩余预算 1.0 - 0.5 秒余量
    assert local.attempts == 0


def test_chain_budget_skips_supported_remote_when_budget_cannot_even_shorten() -> None:
    """剩余预算连 0.5 秒余量都盖不住时,连缩短的尝试也不开,免得必败白试。"""
    state = {"now": 0.0}

    def clock() -> float:
        return state["now"]

    first = BudgetConsumingProvider(
        "remote-a", cost_seconds=6.8, error=TransientEmbedError("503")
    ).bind(state)
    second = OverrideAwareProvider("remote-b")
    second.timeout = 5.0
    local = FakeProvider("local", kind="local")
    service = EmbedService(
        [first, second, local],
        clock=clock,
        remote_chain_budget_seconds=7.0,
    )

    _, channel = service.embed(["你好"])

    assert channel == "local"
    assert second.attempts == 0  # 剩 0.2 秒,减掉余量是负数,不开枪
