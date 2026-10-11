"""规则动作通道（02 计划 §6.2）：关键点阈值规则 → UI action 事件。

三规则（阈值全可配，默认按计划）：
- head_down：nose(0).y > 肩中点(11,12).y + 0.18 持续 1.0s → "请抬头目视前方"
- hand_face：腕点(15 或 16) 入面部包围盒(nose 中心 ±0.12) 持续 1.2s → "避免抓挠小动作"
- side_turn：肩中点.x ∉ [0.35, 0.65] 持续 2.0s → "请回正坐姿"

每 code 冷却 10s；连续性中断即重置计时。计时全部用帧 ts_ms（确定性，可注入时钟）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.backends.types import validate_keypoints

NOSE, L_SHOULDER, R_SHOULDER = 0, 11, 12
L_WRIST, R_WRIST = 15, 16

DEFAULT_CFG: dict = {
    "head_down": {"offset": 0.18, "hold_ms": 1000.0, "text": "请抬头目视前方"},
    "hand_face": {"box": 0.12, "hold_ms": 1200.0, "text": "避免抓挠小动作"},
    "side_turn": {"x_low": 0.35, "x_high": 0.65, "hold_ms": 2000.0, "text": "请回正坐姿"},
    "cooldown_ms": 10000.0,
}


@dataclass(slots=True, frozen=True)
class ActionEvent:
    code: str  # head_down | hand_face | side_turn
    text: str  # UI 提示文案
    ts_ms: float  # 触发帧时间戳


class ActionRules:
    """三条阈值规则评估器；evaluate 逐帧调用，返回本帧新触发的 ActionEvent 列表。"""

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = _merge_cfg(cfg)
        self._hold: dict[str, float | None] = {}
        self._last_fire: dict[str, float] = {}
        self.reset()

    def evaluate(self, pts: np.ndarray, ts_ms: float) -> list[ActionEvent]:
        validate_keypoints(pts)
        events: list[ActionEvent] = []
        if self._head_down(pts, ts_ms):
            events.append(ActionEvent("head_down", self.cfg["head_down"]["text"], float(ts_ms)))
        if self._hand_face(pts, ts_ms):
            events.append(ActionEvent("hand_face", self.cfg["hand_face"]["text"], float(ts_ms)))
        if self._side_turn(pts, ts_ms):
            events.append(ActionEvent("side_turn", self.cfg["side_turn"]["text"], float(ts_ms)))
        return events

    def reset(self) -> None:
        """清空全部计时/冷却状态（换会话或迁移后调用）。"""
        self._hold = {c: None for c in ("head_down", "hand_face", "side_turn")}
        self._last_fire = {}

    # ---- 三条规则 ----

    def _head_down(self, pts: np.ndarray, ts: float) -> bool:
        c = self.cfg["head_down"]
        shoulder_y = (pts[L_SHOULDER, 1] + pts[R_SHOULDER, 1]) / 2.0
        cond = pts[NOSE, 1] > shoulder_y + c["offset"]
        return self._tick("head_down", cond, ts, c["hold_ms"])

    def _hand_face(self, pts: np.ndarray, ts: float) -> bool:
        c = self.cfg["hand_face"]
        box = c["box"]
        nx, ny = pts[NOSE, 0], pts[NOSE, 1]
        cond = any(
            abs(pts[w, 0] - nx) <= box and abs(pts[w, 1] - ny) <= box for w in (L_WRIST, R_WRIST)
        )
        return self._tick("hand_face", cond, ts, c["hold_ms"])

    def _side_turn(self, pts: np.ndarray, ts: float) -> bool:
        c = self.cfg["side_turn"]
        x = (pts[L_SHOULDER, 0] + pts[R_SHOULDER, 0]) / 2.0
        cond = x < c["x_low"] or x > c["x_high"]
        return self._tick("side_turn", cond, ts, c["hold_ms"])

    # ---- 计时/冷却状态机 ----

    def _tick(self, code: str, cond: bool, ts: float, hold_ms: float) -> bool:
        if not cond:
            self._hold[code] = None  # 连续性中断即重置计时
            return False
        hold = self._hold[code]
        if hold is None:
            self._hold[code] = ts
            return False
        if ts - hold < hold_ms:
            return False
        last = self._last_fire.get(code)
        if last is not None and ts - last < self.cfg["cooldown_ms"]:
            return False  # 冷却内：保持计时，不重复触发
        self._last_fire[code] = ts
        self._hold[code] = None  # 下一次触发需重新满足持续条件
        return True


def _merge_cfg(cfg: dict | None) -> dict:
    """默认配置深拷贝 + 调用方覆盖（规则内键级合并）。"""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CFG.items()}
    if cfg:
        for k, v in cfg.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = {**out[k], **v}
            else:
                out[k] = v
    return out
