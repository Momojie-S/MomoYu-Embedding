"""测试全局夹具。

环境隔离:本机 shell 或其他会话可能导出 MOMOYU_EMBED_* 环境变量,
一旦漏进来,配置相关的测试就会测到别的来源的值(假通过/假失败)。
这里统一摘掉;谁的环境变量谁自己 monkeypatch.setenv 精确投放。
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _clean_embed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.upper().startswith("MOMOYU_EMBED_"):
            monkeypatch.delenv(name, raising=False)
