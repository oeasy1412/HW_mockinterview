"""自动切题（用户定稿三触发，其余兜底一律不做）：结束语词表直切 / 答后静音 30s / 评分绿色直切。
绿色 = 均分 ≥GOOD_AVG 且未偏题且评分属于当前题（旧题迟到回流不切，防跳题）；切题与新句均重置静音基线。"""

from __future__ import annotations

from client.router.follow_up import GOOD_AVG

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
        词表仅在本题已有作答后生效（开场礼貌语不误切）；单句即答完的场景由 30s 静音兜底切换。"""
        had_answer = self._answered
        self._answered = True
        self._last_close_ms = ts_ms
        return had_answer and any(p in text for p in self.phrases)

    def on_advance(self) -> None:
        """切题落地后调用：状态清零，新题未作答前不触发静音切。"""
        self._answered = False
        self._last_close_ms = None

    def on_score(self, result_rubric_id: str, current_rubric_id: str,
                 score: dict, off_topic: bool) -> bool:
        """绿色切题判定：维度均分 ≥ GOOD_AVG（与 UI 绿色/追问 good 同口径）、未偏题、
        且评分属于当前题——旧题迟到的评分回流不切（防把新题跳过去）。"""
        if off_topic or result_rubric_id != current_rubric_id:
            return False
        vals = [float(v) for v in (score or {}).values()
                if isinstance(v, (int, float))]
        if not vals:
            return False
        return sum(vals) / len(vals) >= GOOD_AVG

    def tick(self, now_ms: float) -> bool:
        """周期调用（1s ticker）：本题答过且静音满 silence_ms → True。"""
        last = self._last_close_ms  # 局部快照：防 on_advance 并发清 None 后做减法
        if not self._answered or last is None:
            return False
        return now_ms - last >= self.silence_ms
