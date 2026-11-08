"""题库轮换（出题）：与评分引擎同源的 rubric JSON，维护"当前题"游标。
顺序 = JSON 数组序；default 条目只作评分兜底；advance() 环形轮换，每次取题比对 mtime/size 热重载（按 rubric_id 保位，损坏沿用旧库）；rubric_id() 供路由取出题与评分永远同题的口径。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

DEFAULT_FALLBACK = {"rubric_id": "default", "text": "通用面试题"}


class QuestionBank:
    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._stamp: tuple[int, int] | None = None  # (mtime_ns, size)
        self._items: list[dict] = []
        self._idx = 0
        self._lock = threading.Lock()  # advance 在 loop 线程、entry_by_id 在音频泵线程
        self._reload()
        if not self._items:  # 首载即失败（文件缺失）：退化单题默认档，文件出现后会自动接管
            self._items = [dict(DEFAULT_FALLBACK)]

    # ---- 对外 ----

    def current(self) -> dict:
        with self._lock:
            self._reload()
            return self._items[self._idx]

    def advance(self) -> dict:
        with self._lock:
            self._reload()
            self._idx = (self._idx + 1) % len(self._items)
            return self._items[self._idx]

    def rubric_id(self) -> str:
        return self.current().get("rubric_id", "default")

    def entry_by_id(self, rubric_id: str) -> dict:
        """按评分口径的 rubric_id 取题条目；miss（如换题瞬间的在途句）回落当前题。"""
        with self._lock:
            self._reload()
            for item in self._items:
                if item.get("rubric_id") == rubric_id:
                    return item
            return self._items[self._idx]

    @property
    def index(self) -> int:
        """1 起始题号（UI 展示口径）。"""
        return self._idx + 1

    @property
    def total(self) -> int:
        return len(self._items)

    # ---- 热重载 ----

    def _reload(self) -> None:
        try:
            st = self._path.stat()
        except OSError:
            return  # 文件暂不可见：沿用现状，出现后自动接管
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp == self._stamp:
            return
        items = self._parse()
        if items is None:
            return  # 半写入/损坏：保留旧题库，且不更新 stamp（下次取题再试）
        cur = self._items[self._idx].get("rubric_id") if self._items else None
        self._items = items or [dict(DEFAULT_FALLBACK)]
        self._idx = next((i for i, e in enumerate(self._items)
                          if e.get("rubric_id") == cur), 0)
        self._stamp = stamp

    def _parse(self) -> list[dict] | None:
        """读文件 → 有效题目列表；读取/解析失败返回 None（沿用现状），无正式题返回 []。"""
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, list):
            return []
        return [e for e in raw
                if isinstance(e, dict) and e.get("rubric_id") and e["rubric_id"] != "default"]
