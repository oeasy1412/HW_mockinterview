"""字幕锚定：迁移窗口双端 partial 去重，零回跳语义（02 计划 §6.3）。

客户端唯一持有（字幕显示权在 client，与哪端跑 ASR 无关——锚定能跨端工作的前提）。
迁移瞬间 commit() 把旧端在途 partial 固化为锚；此后新端文本分四种：
覆盖锚（剥前缀上屏增量）/ 回跳重复（不上屏）/ 分叉（不上屏+计数告警）/ 无锚直通。
partial 上屏语义 = 增量（锚前缀已在屏上，UI 追加）；final = 整行权威文本，收口即清锚。
单线程使用：只在显示串行化路径上调用。
"""

from __future__ import annotations

import hashlib

#: 尾部 n-gram 指纹长度（字符）。
FINGERPRINT_GRAM = 8


def _tail_fingerprint(text: str) -> str:
    """尾部 8-gram sha256 指纹（指纹告警/遥测对账用，不参与显示逻辑）。"""
    return hashlib.sha256(text[-FINGERPRINT_GRAM:].encode("utf-8")).hexdigest()[:12]


class SubtitleAnchor:
    """跨端字幕去重器。

    统计口径：fork_count=分叉次数（新端文本与锚既不覆盖也非前缀）；
    warn_count=指纹告警次数（当前实现与分叉同源，保留独立字段供其他告警源扩展/fault 计数）。
    """

    def __init__(self) -> None:
        self._last_sid = 0
        self._anchor = ""
        self.anchor_len = 0
        self.fingerprint = ""
        self.fork_count = 0
        self.warn_count = 0

    def commit(self, text: str) -> None:
        """切换瞬间把旧端当前 partial 提交为锚（记 len + 尾部 8-gram 指纹）。"""
        self._anchor = text
        self.anchor_len = len(text)
        self.fingerprint = _tail_fingerprint(text)

    def display(self, sid: int, text: str, final: bool) -> str | None:
        """锚定去重后得上屏文本；None = 本条不上屏。final 收口后锚生命周期随之结束。"""
        if sid < self._last_sid:
            return None  # 旧句迟到，丢
        if sid > self._last_sid:
            self._last_sid = sid
            self._anchor = ""  # 锚属于旧句：跨句即失效
        if self._anchor:
            if text.startswith(self._anchor) and text != self._anchor:
                result: str | None = text[self.anchor_len :]  # 覆盖锚 → 剥前缀，锚消费完毕
                self._anchor = ""
            elif self._anchor.startswith(text):
                result = None  # 回跳/重复 → 不上屏，继续显示锚
            else:
                self.fork_count += 1  # 分叉（指纹告警+fault 计数），等覆盖锚
                self.warn_count += 1
                result = None
        else:
            result = text  # 无锚直通
        if final:
            self._anchor = ""  # 句收口：锚使命结束（含未被覆盖的残留）
        return result
