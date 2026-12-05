"""RemoteProvider 的网络行为测试。

用 httpx.MockTransport 挡住真实网络,验证请求形状、响应解析和错误抛出。
"""

from __future__ import annotations

import httpx
import pytest

from momoyu_embedding.providers.base import TransientEmbedError
from momoyu_embedding.providers.remote import RemoteProvider


def make_provider(
    handler,
    api_key: str = "sk-test",
    base_url: str = "https://api.example.com/v1",
) -> tuple[RemoteProvider, list[httpx.Request]]:
    captured: list[httpx.Request] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return handler(request)

    provider = RemoteProvider(
        base_url=base_url,
        api_key=api_key,
        model="BAAI/bge-m3",
        transport=httpx.MockTransport(recording_handler),
    )
    return provider, captured


def test_embed_reorders_by_index() -> None:
    payload = {
        "data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]
    }
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    vectors = provider.embed(["一", "二"])

    # 响应里 index 是乱序回来的,输出要和输入顺序一致
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]


def test_request_shape_and_auth_header() -> None:
    payload = {"data": [{"index": 0, "embedding": [1.0]}]}
    provider, captured = make_provider(lambda request: httpx.Response(200, json=payload))

    provider.embed(["你好"])

    request = captured[0]
    assert request.url == "https://api.example.com/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer sk-test"
    body = request.read()
    assert b'"model":"BAAI/bge-m3"' in body.replace(b" ", b"")
    assert "你好".encode("utf-8") in body


def test_base_url_trailing_slash_is_normalized() -> None:
    payload = {"data": [{"index": 0, "embedding": [1.0]}]}
    provider, captured = make_provider(
        lambda request: httpx.Response(200, json=payload),
        base_url="https://api.example.com/v1/",
    )

    provider.embed(["你好"])

    assert str(captured[0].url) == "https://api.example.com/v1/embeddings"


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_server_side_and_rate_limit_errors_are_transient(status: int) -> None:
    provider, _ = make_provider(lambda request: httpx.Response(status, json={"error": "x"}))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_read_timeout_is_transient() -> None:
    # 复审 M2:超时必须归类为暂时性故障(只测连接失败的话,把超时踢出分类的变异抓不住)
    def hanging(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("读超时", request=_request)

    provider, _ = make_provider(hanging)

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_malformed_success_body_is_transient() -> None:
    # 200 但内容不是 JSON:远端故障,该冷却,不该算调用方的错
    provider, _ = make_provider(lambda request: httpx.Response(200, content=b"gateway garbage <html>"))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_missing_data_field_is_transient() -> None:
    provider, _ = make_provider(lambda request: httpx.Response(200, json={"object": "list"}))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_blank_key_counts_as_missing() -> None:
    # 复审 L5:纯空白的 key 不能算已配置,否则会发出空 Bearer 头
    provider = RemoteProvider(base_url="https://x/v1", api_key="   ", model="m")

    assert provider.available() is False


def test_client_error_is_not_transient() -> None:
    # 4xx 拒收(比如这批输入超长):等也没有用,不该触发冷却
    provider, _ = make_provider(lambda request: httpx.Response(400, json={"error": "bad input"}))

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        provider.embed(["你好"])

    assert not isinstance(exc_info.value, TransientEmbedError)


def test_connection_failures_are_transient() -> None:
    def broken(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("网络不通", request=_request)

    provider, _ = make_provider(broken)

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_available_depends_on_key() -> None:
    with_key = RemoteProvider(base_url="https://x/v1", api_key="sk-1", model="m")
    without_key = RemoteProvider(base_url="https://x/v1", api_key="", model="m")

    assert with_key.available() is True
    assert without_key.available() is False


def test_keyless_provider_available_and_sends_no_auth() -> None:
    # OVHcloud 匿名档:requires_api_key=False 时空 key 也算可用,且不发认证头
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    provider = RemoteProvider(
        base_url="https://x/v1",
        api_key="",
        model="BAAI/bge-m3",
        requires_api_key=False,
        transport=httpx.MockTransport(handler),
    )

    assert provider.available() is True

    provider.embed(["你好"])

    assert "authorization" not in captured[0].headers


def test_default_timeout_is_public_and_fits_caller_budget() -> None:
    # 三审 L6:构造默认 5 秒;timeout 公开出来,上层算远端链总预算要用它
    provider = RemoteProvider(base_url="https://x/v1", api_key="k", model="m")

    assert provider.timeout == 5.0


# --- 200 但向量值不合格(三审 M2):坏向量不能混进检索库 ---


def test_null_embedding_is_transient() -> None:
    payload = {"data": [{"index": 0, "embedding": None}]}
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_non_numeric_embedding_values_are_transient() -> None:
    payload = {"data": [{"index": 0, "embedding": [0.1, "oops"]}]}
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_inf_values_are_transient(literal: str) -> None:
    # httpx 的 json= 按严格 JSON 拒收 NaN/Inf,手工拼非严格体(远端故障时真会这么吐,
    # Python 的 json 解析器默认也认这些字面量)
    body = '{"data": [{"index": 0, "embedding": [0.1, %s]}]}' % literal
    provider, _ = make_provider(lambda request: httpx.Response(200, content=body.encode()))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_boolean_values_are_transient() -> None:
    # bool 是 int 的子类,True/False 混进向量照样算坏数据
    payload = {"data": [{"index": 0, "embedding": [True, 0.1]}]}
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_empty_embedding_is_transient() -> None:
    payload = {"data": [{"index": 0, "embedding": []}]}
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_dimension_mismatch_is_transient() -> None:
    payload = {
        "data": [
            {"index": 0, "embedding": [1.0, 0.0]},
            {"index": 1, "embedding": [1.0, 0.0, 0.0]},
        ]
    }
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(TransientEmbedError):
        provider.embed(["一", "二"])


def test_duplicate_index_is_transient() -> None:
    payload = {
        "data": [
            {"index": 0, "embedding": [1.0]},
            {"index": 0, "embedding": [0.0]},
        ]
    }
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(TransientEmbedError):
        provider.embed(["一", "二"])


def test_non_integer_index_is_transient() -> None:
    payload = {"data": [{"index": "0", "embedding": [1.0]}]}
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_boolean_index_is_transient() -> None:
    # bool 是 int 的子类,True 当 index 一样是坏数据
    payload = {"data": [{"index": True, "embedding": [1.0]}]}
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_out_of_range_index_is_transient() -> None:
    # 四审低-1d:index 排序后必须恰好是 0 到条数减一,[5,7] 这种对应关系已坏
    payload = {
        "data": [
            {"index": 5, "embedding": [1.0]},
            {"index": 7, "embedding": [0.0]},
        ]
    }
    provider, _ = make_provider(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(TransientEmbedError):
        provider.embed(["一", "二"])


def test_huge_integer_value_is_transient() -> None:
    # 四审低-1b:几百位的大整数在 isinf/isnan 判断时溢出(OverflowError),
    # 也要按坏响应体处理,异常不能逃出冷却分类
    body = '{"data": [{"index": 0, "embedding": [1.0, ' + "9" * 400 + "]}]}"
    provider, _ = make_provider(lambda request: httpx.Response(200, content=body.encode()))

    with pytest.raises(TransientEmbedError):
        provider.embed(["你好"])


def test_httpx_client_uses_configured_timeout() -> None:
    # 四审低-3:预算的前提是「provider.timeout 就是请求真正用的超时」,接线要锁定
    provider = RemoteProvider(base_url="https://x/v1", api_key="k", model="m", timeout_seconds=3.5)

    assert provider._get_client().timeout == httpx.Timeout(3.5)


def test_timeout_override_reaches_httpx_request() -> None:
    # 裁定「多给一次机会」的落地:单次覆盖超时要真的传到 httpx 请求上
    # (httpx 会把单次超时归一化成建连/读/写/取连接四段的字典)
    payload = {"data": [{"index": 0, "embedding": [1.0]}]}
    provider, captured = make_provider(lambda request: httpx.Response(200, json=payload))

    provider.embed(["你好"], timeout_override=2.0)

    assert captured[0].extensions.get("timeout") == httpx.Timeout(2.0).as_dict()
