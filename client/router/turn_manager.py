"""自动切题：结束语词表直接切 + 答后静音超时切（用户定稿，其余兜底一律不做）。
结束语：ASR final 文本命中词表（谢谢/回答完毕/…）→ 立即切；静音：本题至少答过一句后，
距最后一句收口 ≥ silence_ms → 切；新句开口/切题动作都会重置静音基线；切题后未答新题前不触发静音切（防空闲轮换）。
"""

from __future__ import annotations

DEFAULT_PHRASES = ("谢谢", "回答完毕", "以上就是", "说完了")


class TurnManager:
    def __init__(self, silence_ms: float = 30000.0,
                 phrases: tuple[str, ...] = DEFAULT_PHRASES) -> None:
        self.silence_ms = float(silence_ms)
        self.phrases = tuple(phrases)
        self._answered = False           # 本题是否至少收过一句 final
        self._last_close_ms: float | None = None

    def on_sentence(self, text: str, ts_ms: float) -> bool:
        """句收口调用：命中结束语词表返回 True（立即切），否则刷新静音基线返回 False。

        开场礼貌语（首句即"谢谢考官"）不算结束语——词表仅在本题已有作答后生效；
        单句即答完的场景由 30s 静音兜底切换。
        """
        had_answer = self._answered
        self._answered = True
        self._last_close_ms = ts_ms
        return had_answer and any(p in text for p in self.phrases)

    def on_advance(self) -> None:
        """切题落地后调用：状态清零，新题未作答前不触发静音切。"""
        self._answered = False
        self._last_close_ms = None

    def tick(self, now_ms: float) -> bool:
        """周期调用（1s ticker）：本题答过且静音满 silence_ms → True。"""
        last = self._last_close_ms  # 局部快照：防 on_advance 并发清 None 后做减法
        if not self._answered or last is None:
            return False
        return now_ms - last >= self.silence_ms
