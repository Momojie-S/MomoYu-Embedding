"""远端通道:调用 OpenAI 兼容的 /v1/embeddings 接口(默认硅基流动)。

默认模型 BAAI/bge-m3 与本地通道相同,保证两端向量落在同一个空间。
超时、连接失败、限流(429/408)、服务不可用(5xx)以及 200 但响应体不可用
都按暂时性故障抛出,由上层冷却并降级到下一个通道。
可以配任意多个实例(每个有自己的名字),排进 PROVIDER_ORDER 里。
"""

from __future__ import annotations

import math

import httpx

from momoyu_embedding.providers.base import EmbedVector, TransientEmbedError


class RemoteProvider:
    kind = "remote"
    # 声明支持「单次缩短超时」:远端链总预算不够整档超时时,服务会把剩余
    # 预算当作这次尝试的超时传进来(裁定:多给一次机会),而不是直接跳过。
    accepts_timeout_override = True

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 5.0,
        *,
        name: str = "remote",
        requires_api_key: bool = True,
        transport: httpx.Transport | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = (api_key or "").strip()  # 纯空白的 key 等于没配
        # 公开出来:上层算远端链总预算时,要知道这个远端最多等多久。
        self.timeout = timeout_seconds
        self._requires_api_key = requires_api_key
        # transport 只给测试注入 MockTransport 用,生产恒为 None(httpx 自建连接池)。
        self._transport = transport
        self._client: httpx.Client | None = None

    def available(self) -> bool:
        # 声明免 key 的远端(如 OVHcloud 匿名档)没有 key 也算可用。
        return bool(self._api_key) or not self._requires_api_key

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            headers = {}
            if self._api_key:  # 免 key 通道不发认证头,免得空的 Bearer 被严格端点拒收
                headers["Authorization"] = f"Bearer {self._api_key}"
            self._client = httpx.Client(
                headers=headers,
                timeout=self.timeout,
                transport=self._transport,
            )
        return self._client

    def embed(
        self,
        texts: list[str],
        *,
        timeout_override: float | None = None,
    ) -> list[EmbedVector]:
        # 连接失败、超时属于暂时性故障,等一等可能就好
        request_kwargs: dict = {}
        if timeout_override is not None:
            # 单次覆盖超时;注意 httpx 的 timeout=None 意为「禁用超时」,
            # 所以只在需要覆盖时传
            request_kwargs["timeout"] = timeout_override
        try:
            resp = self._get_client().post(
                f"{self.base_url}/embeddings",
                json={"model": self.model, "input": texts},
                **request_kwargs,
            )
        except httpx.TransportError as exc:
            raise TransientEmbedError(f"远端连接失败: {type(exc).__name__}: {exc}") from exc
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # 限流、请求超时(408)和服务端错误是暂时性的;其余 4xx 是这批输入
            # 或配置的问题,等也没用
            if resp.status_code in (429, 408) or resp.status_code >= 500:
                raise TransientEmbedError(f"远端暂时性故障: HTTP {resp.status_code}") from exc
            raise
        # 200 但内容不可用同样是远端故障:解析失败、缺 data、条目残缺都按暂时性处理。
        # 值校验也放进这个 try:超大整数在 isinf/isnan 判断时溢出(OverflowError),
        # 同样是坏响应体,不能让异常逃出去绕过冷却。
        try:
            payload = resp.json()
            data = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in data]
            indexes = [item["index"] for item in data]
            self._validate_vectors(vectors, indexes)
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise TransientEmbedError(f"远端返回了不可用的响应体: {type(exc).__name__}: {exc}") from exc
        return vectors

    @staticmethod
    def _validate_vectors(vectors: list, indexes: list) -> None:
        # 形状对了值也可能是坏的:上游故障时会吐出 null、NaN 或维度不齐的半截向量。
        # 坏向量混进检索库会长期污染结果,这里逐条校验,不合格按暂时性故障
        # 让上层冷却降级。
        def _bad(msg: str) -> TransientEmbedError:
            return TransientEmbedError(f"远端返回的向量不合格: {msg}")

        if any(isinstance(i, bool) or not isinstance(i, int) for i in indexes):
            raise _bad("index 不是整数")
        # 排序后必须恰好是 0 到条数减一:重复(0,0)或跳号(5,7)都意味着
        # 向量和输入的对应关系已经坏了
        if indexes != list(range(len(indexes))):
            raise _bad("index 不连续,与输入的对应关系不可信")
        dim: int | None = None
        for pos, vec in enumerate(vectors):
            if not isinstance(vec, list) or not vec:
                raise _bad(f"第 {pos} 条不是非空列表")
            for value in vec:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise _bad(f"第 {pos} 条含非数值元素")
                if math.isinf(value) or math.isnan(value):
                    raise _bad(f"第 {pos} 条含 Inf/NaN")
            if dim is None:
                dim = len(vec)
            elif len(vec) != dim:
                raise _bad(f"维度不一致: 第 0 条 {dim} 维,第 {pos} 条 {len(vec)} 维")

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
