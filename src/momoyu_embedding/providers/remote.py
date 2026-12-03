"""远端通道:调用 OpenAI 兼容的 /v1/embeddings 接口(默认硅基流动)。

默认模型 BAAI/bge-m3 与本地通道相同,保证两端向量落在同一个空间。
限流(429)、超时、服务不可用都按异常抛出,由上层降级到本地。
"""

from __future__ import annotations

import httpx

from momoyu_embedding.providers.base import EmbedVector


class RemoteProvider:
    name = "remote"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._client: httpx.Client | None = None

    def available(self) -> bool:
        return bool(self._api_key)

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout,
            )
        return self._client

    def embed(self, texts: list[str]) -> list[EmbedVector]:
        resp = self._get_client().post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": texts},
        )
        resp.raise_for_status()
        payload = resp.json()
        # 按 index 归位,保证输出顺序和输入一致
        data = sorted(payload["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
