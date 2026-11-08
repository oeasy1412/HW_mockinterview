"""评分驱动的面试官追问：多维评分 → 三档应对（差=本句偏题或低分；好=高分；一般=点名未命中点）。
一句一报、无状态：每句按本句得分独立判断直接出卡片，无冷却无节流；
仅 NaN/负值等异常置信拦截。命中判定只看本句 choice；话术可被题库 follow_ups 覆盖。"""

from __future__ import annotations

from dataclasses import dataclass

from common.backends.types import ScoreResult

GOOD_AVG = 3.5
BAD_AVG = 2.5

DEFAULT_TEXT = {
    "good": "回答得不错，要点覆盖得比较全面。",
    "bad": "回答可能偏题或存在事实性错误，请结合题意再讲讲你的想法。",
}
MID_NO_LABEL = "请再展开讲讲具体的做法和思路。"


@dataclass
class FollowUp:
    tier: str  # "good" | "mid" | "bad"
    text: str


class FollowUpAdvisor:
    """无状态：每句独立判断，档位只由本句得分决定（与评分面板的维度着色同口径）。"""

    def on_score(self, result: ScoreResult, rubric: dict) -> FollowUp | None:
        """按本句评分给出追问；仅异常置信（NaN/负值）返回 None。"""
        conf = float(result.confidence)
        if not conf >= 0.0:  # NaN 比较恒 False → 一并拦截
            return None

        if result.off_topic:
            tier = "bad"
        else:
            vals = [float(v) for v in (result.score or {}).values() if is_float(v)]
            avg = sum(vals) / len(vals) if vals else None
            if avg is not None and avg >= GOOD_AVG:
                tier = "good"
            elif avg is not None and avg < BAD_AVG:
                tier = "bad"
            else:
                tier = "mid"
        return FollowUp(tier, self._text(tier, result.choice, rubric))

    # ---- 内部 ----

    @staticmethod
    def _missed(choice: list[str], rubric: dict) -> list[str]:
        keys = list((rubric.get("choice_criteria") or {}).keys())
        return [k for k in keys if k not in choice]

    @staticmethod
    def _text(tier: str, choice: list[str], rubric: dict) -> str:
        overrides = rubric.get("follow_ups") or {}
        if tier == "mid":
            missed = FollowUpAdvisor._missed(choice, rubric)
            base = f"请再详细讲讲「{missed[0]}」方面。" if missed else MID_NO_LABEL
            return str(overrides.get("mid", base))
        return str(overrides.get(tier, DEFAULT_TEXT[tier]))


def is_float(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False
