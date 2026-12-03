"""服务配置。

所有配置项都能用环境变量覆盖,变量名 = 前缀 MOMOYU_EMBED_ + 字段名大写,
例如 MOMOYU_EMBED_PORT=21010、MOMOYU_EMBED_REMOTE_API_KEY=sk-xxx。
也支持从项目根目录的 .env 读取(便于放密钥,不入库)。
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MOMOYU_EMBED_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- HTTP 服务 ---
    # 21010:老莫分配的 MomoYu 项目专用段 21000-21099,台账见 MomoYu 仓 docs/ports.md
    host: str = "127.0.0.1"
    port: int = 21010

    # --- 通道顺序 ---
    # 逗号分隔,排前面的先试,失败自动切下一个。
    # local = 本机 CPU 推理(隐私优先);remote = 远端 API(兜底/离线本机不可用时)。
    provider_order: str = "local,remote"

    # --- 本地通道 ---
    # 与远端保持同一个模型是双端向量互通的前提,改动需两边同步。
    local_model: str = "BAAI/bge-m3"
    # True 则服务启动时就加载模型(首次请求无冷启动);默认懒加载,服务秒起。
    preload_local: bool = False

    # --- 远端通道(OpenAI 兼容,默认硅基流动) ---
    remote_base_url: str = "https://api.siliconflow.cn/v1"
    # 未配置 key 时远端通道视为不可用,请求全部走本地。
    remote_api_key: str = ""
    remote_model: str = "BAAI/bge-m3"
    remote_timeout_seconds: float = 15.0


settings = Settings()
