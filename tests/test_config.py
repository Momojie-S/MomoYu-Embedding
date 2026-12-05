"""配置解析与 build_service 组装的测试。

不读真实 .env(_env_file=None),环境变量用 monkeypatch 精确投放。
"""

from __future__ import annotations

import json

import pytest

from momoyu_embedding.config import RemoteConfig, Settings
from momoyu_embedding.main import build_service


def test_default_order_is_cloud_first() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.provider_order == "remote,local"
    assert cfg.local_idle_unload_seconds == 1800
    assert cfg.provider_cooldown_seconds == 150.0


def test_default_remote_timeout_fits_caller_budget() -> None:
    # 复审 H2:调用方单条预算 10 秒,远端默认超时必须明显小于它,
    # 否则「远端失败落本地」的兜底链路会先超时
    cfg = Settings(_env_file=None)
    assert cfg.remote_timeout_seconds == 5.0
    assert cfg.remote_timeout_seconds < 10
    assert RemoteConfig(name="x", base_url="https://x/v1").timeout_seconds == 5.0


def test_flat_vars_still_build_single_remote() -> None:
    cfg = Settings(_env_file=None, remote_api_key="sk-x")

    remotes = cfg.resolved_remotes()

    assert len(remotes) == 1
    assert remotes[0].name == "remote"
    assert remotes[0].base_url == "https://api.siliconflow.cn/v1"
    assert remotes[0].api_key == "sk-x"


def test_remotes_json_env_is_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    remotes_json = json.dumps(
        [
            {"name": "siliconflow", "base_url": "https://api.siliconflow.cn/v1", "api_key": "sk-a"},
            {"name": "free-cloud", "base_url": "https://api.example.com/v1", "api_key": "sk-b", "timeout_seconds": 8.0},
        ]
    )
    monkeypatch.setenv("MOMOYU_EMBED_REMOTES", remotes_json)

    cfg = Settings(_env_file=None)

    remotes = cfg.resolved_remotes()
    assert [r.name for r in remotes] == ["siliconflow", "free-cloud"]
    assert remotes[1].timeout_seconds == 8.0
    assert remotes[1].model == "BAAI/bge-m3"  # 默认同模型


def test_remotes_list_take_precedence_over_flat_vars() -> None:
    cfg = Settings(
        _env_file=None,
        remotes=[RemoteConfig(name="only", base_url="https://x/v1", api_key="k")],
        remote_api_key="sk-flat",
    )

    assert [r.name for r in cfg.resolved_remotes()] == ["only"]


def test_build_service_with_named_remotes() -> None:
    cfg = Settings(
        _env_file=None,
        provider_order="siliconflow,local",
        remotes=[RemoteConfig(name="siliconflow", base_url="https://x/v1", api_key="k")],
    )

    service, table = build_service(cfg)

    assert service.provider_names == ["siliconflow", "local"]
    assert set(table) == {"local", "siliconflow"}
    assert table["siliconflow"].available() is True


def test_build_service_rejects_unknown_order_name() -> None:
    cfg = Settings(_env_file=None, provider_order="remote,local,nope")

    with pytest.raises(ValueError) as exc_info:
        build_service(cfg)

    message = str(exc_info.value)
    assert "nope" in message
    assert "可选" in message  # 错误信息要列出可选的通道名


def test_build_service_rejects_duplicate_remote_name() -> None:
    cfg = Settings(
        _env_file=None,
        remotes=[
            RemoteConfig(name="dup", base_url="https://x/v1", api_key="k"),
            RemoteConfig(name="dup", base_url="https://y/v1", api_key="k"),
        ],
    )

    with pytest.raises(ValueError) as exc_info:
        build_service(cfg)

    assert "重复" in str(exc_info.value)


def test_build_service_rejects_remote_named_local() -> None:
    cfg = Settings(
        _env_file=None,
        remotes=[RemoteConfig(name="local", base_url="https://x/v1", api_key="k")],
    )

    with pytest.raises(ValueError) as exc_info:
        build_service(cfg)

    assert "重复" in str(exc_info.value)


def test_build_service_with_keyless_remote() -> None:
    # OVHcloud 匿名档:不配 key,声明 requires_api_key=False 即可用
    cfg = Settings(
        _env_file=None,
        provider_order="ovh,local",
        remotes=[RemoteConfig(name="ovh", base_url="https://ovh.example/v1", requires_api_key=False)],
    )

    service, table = build_service(cfg)

    assert service.provider_names == ["ovh", "local"]
    assert table["ovh"].available() is True


def test_build_service_wires_cooldown_and_idle_unload() -> None:
    # 配置必须真的接到服务上(审查发现过"配置了但没接线"的假通过)
    cfg = Settings(
        _env_file=None,
        provider_cooldown_seconds=11.5,
        local_idle_unload_seconds=77,
    )

    service, table = build_service(cfg)

    assert service._cooldown_seconds == 11.5
    assert table["local"]._idle_seconds == 77


def test_build_service_wires_remote_timeout() -> None:
    # 复审 H2 的配套:超时接线也要有测试锁定(timeout 已公开,供链总预算读取)
    cfg = Settings(_env_file=None, remote_timeout_seconds=3.5)

    _, table = build_service(cfg)

    assert table["remote"].timeout == 3.5


def test_chain_budget_default_and_wiring() -> None:
    # 三审 M1:远端链总预算默认 7 秒(给调用方 10 秒预算留出本地推理时间),
    # 且必须真的接到服务上——审查抓到过「配置了但没接线」的假通过
    cfg = Settings(_env_file=None)
    assert cfg.remote_chain_budget_seconds == 7.0

    service, _ = build_service(cfg)
    assert service._chain_budget == 7.0

    service2, _ = build_service(Settings(_env_file=None, remote_chain_budget_seconds=9.25))
    assert service2._chain_budget == 9.25  # 合法预算(须大于默认远端超时 5 + 0.5),接线生效


def test_timeouts_and_budget_reject_inf_and_nan() -> None:
    # inf/nan 溜进超时或预算的话,「剩的不够就跳过」的比较永远不成立,预算形同虚设
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            RemoteConfig(name="x", base_url="https://x/v1", timeout_seconds=bad)
        with pytest.raises(ValueError):
            Settings(_env_file=None, remote_timeout_seconds=bad)
        with pytest.raises(ValueError):
            Settings(_env_file=None, remote_chain_budget_seconds=bad)


def test_chain_budget_rejects_negative() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, remote_chain_budget_seconds=-1)


def test_providers_expose_kind_for_chain_budget() -> None:
    # 服务靠 kind 区分「本地兜底不受远端链预算管」;两个实现都不能漏这个属性
    cfg = Settings(_env_file=None, provider_order="remote,local", remote_api_key="sk-x")

    _, table = build_service(cfg)

    assert table["local"].kind == "local"
    assert table["remote"].kind == "remote"


def test_model_mismatch_warns_only_for_comparable_local_ids(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    # 本地是 HF 模型 ID 且与远端不同:要告警(向量不同空间的红线)
    cfg = Settings(
        _env_file=None,
        local_model="BAAI/bge-m3",
        remote_model="BAAI/bge-large-zh-v1.5",
    )
    with caplog.at_level(logging.WARNING, logger="momoyu_embedding"):
        build_service(cfg)
    assert any("不在同一空间" in r.message for r in caplog.records)

    # 本地是本地路径:没法和远端 ID 严格比对,不该每次启动都误报(复审 M3)
    caplog.clear()
    cfg2 = Settings(
        _env_file=None,
        local_model=r"D:\code\models\bge-m3",
        remote_model="bge-m3",
    )
    with caplog.at_level(logging.WARNING, logger="momoyu_embedding"):
        build_service(cfg2)
    assert not any("不在同一空间" in r.message for r in caplog.records)

    # 两边模型完全一致:更不该告警
    caplog.clear()
    cfg3 = Settings(
        _env_file=None,
        local_model="BAAI/bge-m3",
        remote_model="BAAI/bge-m3",
    )
    with caplog.at_level(logging.WARNING, logger="momoyu_embedding"):
        build_service(cfg3)
    assert not any("不在同一空间" in r.message for r in caplog.records)


def test_default_cooldown_beats_caller_budget() -> None:
    # 调用方(MomoYu-Soul)自己的冷却默认 120 秒;我们的冷却要比它长,
    # 否则会形成「调用方每次都先撞一次远端超时」的死循环(审查高-1)。
    cfg = Settings(_env_file=None)
    assert cfg.provider_cooldown_seconds > 120


def test_build_service_rejects_duplicate_names_in_order() -> None:
    cfg = Settings(_env_file=None, provider_order="remote,remote,local")

    with pytest.raises(ValueError) as exc_info:
        build_service(cfg)

    assert "重复" in str(exc_info.value)


def test_build_service_rejects_blank_remote_name() -> None:
    cfg = Settings(
        _env_file=None,
        remotes=[RemoteConfig(name=" ", base_url="https://x/v1", api_key="k")],
    )

    with pytest.raises(ValueError) as exc_info:
        build_service(cfg)

    assert "空白" in str(exc_info.value)


def test_remote_config_rejects_non_positive_timeout() -> None:
    with pytest.raises(ValueError):
        RemoteConfig(name="x", base_url="https://x/v1", timeout_seconds=0)


def test_build_service_warns_when_remote_timeout_fills_budget(caplog: pytest.LogCaptureFixture) -> None:
    # 四审中-1 + 裁定「多一次机会」:超时 + 0.5 ≥ 预算的远端不报废,改为每次
    # 以缩短的超时尝试,启动时告警提醒确认,不再拒绝启动
    import logging

    tight = Settings(
        _env_file=None,
        remote_timeout_seconds=6.5,
        remote_chain_budget_seconds=7.0,
    )
    with caplog.at_level(logging.WARNING, logger="momoyu_embedding"):
        build_service(tight)
    assert any("缩短的超时" in r.message for r in caplog.records)

    # 预算宽裕(超时 + 0.5 < 预算):不告警
    caplog.clear()
    roomy = Settings(
        _env_file=None,
        remote_timeout_seconds=6.5,
        remote_chain_budget_seconds=9.0,
    )
    with caplog.at_level(logging.WARNING, logger="momoyu_embedding"):
        build_service(roomy)
    assert not any("缩短的超时" in r.message for r in caplog.records)

    # 预算 0 = 关闭:不校验也不告警
    caplog.clear()
    off = Settings(
        _env_file=None,
        remote_timeout_seconds=9.0,
        remote_chain_budget_seconds=0,
    )
    with caplog.at_level(logging.WARNING, logger="momoyu_embedding"):
        build_service(off)
    assert not any("缩短的超时" in r.message for r in caplog.records)


def test_cooldown_rejects_inf_and_nan() -> None:
    # 四审低-5:inf 冷却等于永久冷却,nan 冷却等于静默失效,时长字段一并拒收
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            Settings(_env_file=None, provider_cooldown_seconds=bad)
