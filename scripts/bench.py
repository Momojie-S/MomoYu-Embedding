"""本地 CPU 推理基准:测冷启动、单条延迟、批量吞吐、内存占用。

用法:
    uv run python scripts/bench.py

场景按真实使用模式设计(记忆服务):
- 单条短文本:记忆写入/检索查询的典型形态(几十字)
- 单条长文本:整段对话/长笔记归档
- 批量写入:一次归档一批记忆条目
"""

from __future__ import annotations

import os
import time

import psutil
from sentence_transformers import SentenceTransformer

# 与服务配置同源:优先本地目录(避免碰网),默认 HF 名
MODEL_NAME = os.environ.get("MOMOYU_EMBED_LOCAL_MODEL", "BAAI/bge-m3")


def report(label: str, elapsed: float, count: int) -> None:
    per_item = elapsed / count * 1000
    print(f"{label:<28} 总耗时 {elapsed:7.2f}s   平均 {per_item:8.1f} ms/条")


def main() -> None:
    process = psutil.Process()

    t0 = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    load_seconds = time.perf_counter() - t0
    rss_loaded_mb = process.memory_info().rss / 1024 / 1024
    print(f"模型加载                     {load_seconds:.1f}s   常驻内存 {rss_loaded_mb:.0f} MB")

    # 热身:让 PyTorch 完成首次执行的各类初始化
    model.encode(["这是一条热身文本,不计入统计。"])

    short_texts = [
        "莫莫鱼今天学会了用咖啡机做拿铁,奶泡打得很绵密。",
        "老莫说下周要一起 review 记忆库的设计文档。",
        "把 MomoYu-Soul 的向量检索接口对接到 embed 服务上。",
        "鼠尾草绿的百褶裙和白色 oversize 衬衫最搭。",
    ] * 25  # 100 条短文本

    long_text = (
        "今天和人聊了两个小时关于记忆服务的架构。讨论的起点是向量库的选型,从 "
        "Qdrant、Milvus、pgvector 一路比下来,最后发现个人量级根本不需要专门装一个向量数据库,"
        "sqlite 存 json 加 numpy 矩阵暴力算内积就足够快。然后聊到嵌入模型,本地跑 bge-m3 "
        "还是调硅基流动的免费 API,关键洞察是双端必须同一个模型,否则切换通道时全部向量要重算。"
        "再往后是人格注入的设计,会话开始时把性格描述拼进 system prompt,让同一个智能体在不同"
        "运行环境里表现一致。散会前定了一个小目标:先把嵌入服务单独跑起来,别的都等它验证完。"
    )

    print("\n--- 单条延迟(逐条调用) ---")
    for _ in range(3):
        model.encode(short_texts[0])
    t0 = time.perf_counter()
    n_short = 20
    for i in range(n_short):
        model.encode([short_texts[i % len(short_texts)]])
    report(f"短文本 ~40 字 x{n_short}", time.perf_counter() - t0, n_short)

    for _ in range(2):
        model.encode([long_text])
    n_long = 10
    t0 = time.perf_counter()
    for _ in range(n_long):
        model.encode([long_text])
    report(f"长文本 ~800 字 x{n_long}", time.perf_counter() - t0, n_long)

    print("\n--- 批量吞吐 ---")
    t0 = time.perf_counter()
    model.encode(short_texts, batch_size=16)
    report(f"批量 100 条短文本", time.perf_counter() - t0, len(short_texts))

    rss_final_mb = process.memory_info().rss / 1024 / 1024
    print(f"\n推理期间常驻内存: {rss_final_mb:.0f} MB")


if __name__ == "__main__":
    main()
