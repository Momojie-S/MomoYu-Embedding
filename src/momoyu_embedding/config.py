"""服务配置。

所有配置项都能用环境变量覆盖,变量名 = 前缀 MOMOYU_EMBED_ + 字段名大写,
例如 MOMOYU_EMBED_PORT=21010、MOMOYU_EMBED_REMOTE_API_KEY=sk-xxx。
也支持从项目根目录的 .env 读取(便于放密钥,不入库)。

远端通道有两种配法:
- 平铺变量(REMOTE_BASE_URL/REMOTE_API_KEY/...):单个远端,名叫 remote,向后兼容;
- REMOTES:JSON 列表,每项带自己的名字,可以配任意多个远端(后续加免费云端用)。
  配了 REMOTES 就忽略平铺变量。
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RemoteConfig(BaseModel):
    """一个远端通道的定义。name 会出现在 PROVIDER_ORDER 和 /healthz 里。"""

    name: str = Field(min_length=1)
    base_url: str
    api_key: str = ""
    # 允许匿名调用的远端(如 OVHcloud AI Endpoints 免 key 档)设为 False:
    # available() 不再要求配了 key 才算可用。
    requires_api_key: bool = True
    model: str = "BAAI/bge-m3"
    # 默认 5 秒:主要调用方(MomoYu-Soul)单条文本预算 10 秒,整条远端链还有
    # 总预算(REMOTE_CHAIN_BUDGET_SECONDS,见 Settings)兜底;单远端超时管的是
    # 「这个远端最多等多久」,总预算管的是「远端们合计最多等多久」。慢的远端
    # 不该占在链路前面,调大超时解决不了它的慢。
    timeout_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False)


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
    # 逗号分隔,排前面的先试,失败自动切下一个。名字来自 local + 各远端的名字。
    # 云端优先(2026-12-05 裁定):硅基流动 bge-m3 免费档打头,本地模型退居兜底;
    # 远端没配 key 时该通道自动跳过,顺序本身是安全的。
    provider_order: str = "remote,local"

    # --- 本地通道 ---
    # 与远端保持同一个模型是双端向量互通的前提,改动需两边同步。
    local_model: str = "BAAI/bge-m3"
    # True 则服务启动时就加载模型(首次请求无冷启动);默认懒加载,服务秒起。
    preload_local: bool = False
    # 本地模型空闲多少秒后自动卸载释放内存(约 2.5GB);0 = 永不卸载。
    # 卸载后再用到会重新懒加载,冷启动代价由下一次请求承担。
    local_idle_unload_seconds: int = 1800

    # --- 失败冷却 ---
    # 某通道发生暂时性故障(超时/连接失败/限流/408/5xx/200 但响应体不可用)后,
    # 这么多秒内的请求直接跳过它,不再白等一次失败;冷却过后第一次成功即解除。
    # 0 = 关闭。inf 会让冷却永不结束、nan 会让冷却静默失效,都拒收。
    # 默认 150 要盖过调用方(MomoYu-Soul)自己的 120 秒冷却:调用方冷却结束再来
    # 请求时,远端的冷却还没结束,请求直接落到已热身的本地通道,不会形成
    # 「每次都先撞一次远端超时」的死循环。
    provider_cooldown_seconds: float = Field(default=150.0, allow_inf_nan=False)

    # --- 远端链总预算 ---
    # 一条请求里,所有远端通道合计最多等这么多秒:超时、失败、冷却消耗的都是
    # 这个额度,额度用完就不再尝试下一个远端,直接落本地。本地通道不受它管。
    # 预算只在开试前看一眼:常见故障(超时、连接失败)下兜底耗时因此有上界,
    # 但管不住开试后的慢响应(httpx 的超时是分段计的,不是整次请求的总时长)。
    # 默认 7 秒:给调用方 10 秒预算留出本地推理的时间。0 = 关闭(逐个试到底)。
    # 每个远端的 timeout_seconds + 0.5 若不小于预算,该远端每次都会以缩短的
    # 超时(预算减 0.5 秒)尝试——裁定是多给一次机会,不是报废;启动时打告警
    # 提醒确认(main.build_service)。
    remote_chain_budget_seconds: float = Field(default=7.0, ge=0, allow_inf_nan=False)

    # --- 远端通道(OpenAI 兼容) ---
    # 多远端列表:以后找到新的免费云端,在这里加一项、把名字排进 PROVIDER_ORDER 即可。
    remotes: list[RemoteConfig] = []
    # 平铺单远端变量,仅在 REMOTES 未配置时生效(向后兼容),合成的通道名叫 remote。
    remote_base_url: str = "https://api.siliconflow.cn/v1"
    # 未配置 key 时远端通道视为不可用,请求按顺序落到后面的通道。
    remote_api_key: str = ""
    remote_model: str = "BAAI/bge-m3"
    remote_timeout_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False)

    def resolved_remotes(self) -> list[RemoteConfig]:
        """实际生效的远端列表:REMOTES 优先,否则用平铺变量合成一个名叫 remote 的远端。"""
        if self.remotes:
            return self.remotes
        return [
            RemoteConfig(
                name="remote",
                base_url=self.remote_base_url,
                api_key=self.remote_api_key,
                model=self.remote_model,
                timeout_seconds=self.remote_timeout_seconds,
            )
        ]


settings = Settings()
