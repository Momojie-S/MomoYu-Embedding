"""远端通道:调用 OpenAI 兼容的 /v1/embeddings 接口(默认硅基流动)。

默认模型 BAAI/bge-m3 与本地通道相同,保证两端向量落在同一个空间。
限流(429)、超时、服务不可用都按异常抛出,由上层降级到下一个通道。
可以配任意多个实例(每个有 own 名字),排进 PROVIDER_ORDER 里。
"""

from __future__ import annotations

import httpx

from momoyu_embedding.providers.base import EmbedVector, TransientEmbedError


class RemoteProvider:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 15.0,
        *,
        name: str = "remote",
        requires_api_key: bool = True,
        transport: httpx.Transport | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = (api_key or "").strip()  # 纯空白的 key 等于没配
        self._timeout = timeout_seconds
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
                timeout=self._timeout,
                transport=self._transport,
            )
        return self._client

    def embed(self, texts: list[str]) -> list[EmbedVector]:
        # 连接失败、超时属于暂时性故障,等一等可能就好
        try:
            resp = self._get_client().post(
                f"{self.base_url}/embeddings",
                json={"model": self.model, "input": texts},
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
        # 200 但内容不可用同样是远端故障:解析失败、缺 data、条目残缺都按暂时性处理
        try:
            payload = resp.json()
            data = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in data]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise TransientEmbedError(f"远端返回了不可用的响应体: {type(exc).__name__}: {exc}") from exc
        return vectors

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
