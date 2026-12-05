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
