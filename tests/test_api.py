"""HTTP 层合同测试。

用假 service 替换模块级的 service,不加载真模型,验证 /v1/embeddings 的
OpenAI 兼容格式和 /healthz 的结构。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import momoyu_embedding.main as main_module
from momoyu_embedding.main import app


class FakeService:
    provider_names = ["local"]

    def cooldown_remaining(self, name: str) -> float:
        return 0.0

    def embed(self, texts: list[str]) -> tuple[list[list[float]], str]:
        self.last_texts = texts
        return [[1.0, 0.0] for _ in texts], "local"


class FailingService(FakeService):
    def embed(self, texts: list[str]) -> tuple[list[list[float]], str]:
        raise RuntimeError("所有嵌入通道都失败:\nlocal: 熔断\nremote: 没配 key")


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    # 万一运行环境配了 PRELOAD_LOCAL,lifespan 会去加载真模型,把测试拖慢 8 秒;
    # 这些合同测试不关心预加载,统一钉死为关(四审低-4)
    monkeypatch.setattr(main_module.settings, "preload_local", False)
    monkeypatch.setattr(main_module, "service", FakeService())
    return TestClient(app)


def test_single_string_input(client: TestClient) -> None:
    resp = client.post("/v1/embeddings", json={"model": "BAAI/bge-m3", "input": "你好"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert body["data"][0]["index"] == 0
    assert body["data"][0]["object"] == "embedding"
    assert isinstance(body["data"][0]["embedding"], list)
    assert body["usage"]["total_tokens"] > 0


def test_batch_input_preserves_order(client: TestClient) -> None:
    resp = client.post(
        "/v1/embeddings",
        json={"input": ["第一条", "第二条", "第三条"]},
    )

    assert resp.status_code == 200
    indexes = [item["index"] for item in resp.json()["data"]]
    assert indexes == [0, 1, 2]


def test_empty_list_is_rejected(client: TestClient) -> None:
    resp = client.post("/v1/embeddings", json={"input": []})

    assert resp.status_code == 422


def test_all_channels_down_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_module.settings, "preload_local", False)  # 同上,不加载真模型
    monkeypatch.setattr(main_module, "service", FailingService())
    with TestClient(app) as test_client:
        resp = test_client.post("/v1/embeddings", json={"input": "你好"})

    assert resp.status_code == 503
    assert "通道" in resp.json()["detail"]


def test_healthz_shape(client: TestClient) -> None:
    resp = client.get("/healthz")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "provider_order" in body
    assert "local" in body["providers"]
    assert len(body["providers"]) >= 1
    for entry in body["providers"].values():
        assert entry["kind"] in ("local", "remote")
        assert "available" in entry
        assert "model" in entry
        assert isinstance(entry["in_order"], bool)  # 配了但没排进顺序的通道不会被调用
        assert isinstance(entry["cooldown_remaining_sec"], int)  # 排查"为什么变慢"要看它
    # 本地通道独有:模型当前是否在内存里
    assert "loaded" in body["providers"]["local"]
    remote_entries = [e for e in body["providers"].values() if e["kind"] == "remote"]
    assert all("loaded" not in e for e in remote_entries)


def test_shutdown_stops_idle_unload_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    # 复审 L3:退出时要真的停掉本地通道的卸载线程,别只靠 daemon 兜底
    import threading

    # 万一运行环境配了 PRELOAD_LOCAL,lifespan 会对替身做预加载然后炸掉;
    # 本测试只看收尾,把预加载钉死为关(三审 L2)
    monkeypatch.setattr(main_module.settings, "preload_local", False)

    stop_event = threading.Event()
    stopped = {"called": False}

    class SpyLocal:
        name = "local"
        model = "m"

        def available(self) -> bool:
            return True

        def shutdown(self) -> None:
            stopped["called"] = True
            stop_event.set()

    monkeypatch.setattr(main_module, "provider_table", {"local": SpyLocal()})
    with TestClient(app):
        pass

    assert stopped["called"] is True
    assert stop_event.is_set()
