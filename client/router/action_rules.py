"""规则动作通道：四条可配阈值规则（head_down/hand_face/side_turn/shoulder_raise）→ UI action 事件。
face=|nose.y−mouth.y| 作自适应"脸尺"，阈值随人脸大小缩放；判定只用几何比例，与摄像头距离无关。"""

from __future__ import annotations

from dataclasses import dataclass

import math

import numpy as np

from common.backends.types import validate_keypoints

NOSE, MOUTH = 0, 10
L_EAR, R_EAR = 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16

DEFAULT_CFG: dict = {
    "head_down": {"pitch_deg": 25.0, "hold_ms": 300.0, "text": "请目视前方"},
    "hand_face": {"radius": 0.25, "hold_ms": 300.0, "text": "请避免抓挠小动作"},
    "side_turn": {"x_low": 0.35, "x_high": 0.65, "hold_ms": 400.0, "text": "请坐到镜头中间"},
    "shoulder_raise": {"face_k": 2.0, "hold_ms": 300.0, "text": "请放松肩膀"},
    "repeat_ms": 2000.0,  # 持续违规期间的重报间隔（一直提醒，直到改了）
    "gap_ms": 250.0,  # 确认窗内允许的单次关键点毛刺间隙（超过才作废重计）
    "clear_ms": 0.0,  # 默认不冷却：违规一消失即重新武装（gap_ms 是唯一防抖）
}

_CODES = ("head_down", "hand_face", "side_turn", "shoulder_raise")


@dataclass(slots=True, frozen=True)
class ActionEvent:
    code: str  # head_down | hand_face | side_turn | shoulder_raise
    text: str  # UI 提示文案
    ts_ms: float  # 触发帧时间戳


class ActionRules:
    """四条阈值规则评估器；evaluate 逐帧调用，返回本帧新触发的 ActionEvent 列表。"""

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = _merge_cfg(cfg)
        self.reset()

    def evaluate(self, pts: np.ndarray, ts_ms: float) -> list[ActionEvent]:
        validate_keypoints(pts)
        events: list[ActionEvent] = []
        pitch_hot = self._pitch_deg(pts) > self.cfg["head_down"]["pitch_deg"]
        fired = (
            self._head_down(pts, ts_ms),
            self._hand_face(pts, ts_ms),
            self._side_turn(pts, ts_ms),
            self._shoulder_raise(pts, ts_ms, suppress=pitch_hot),  # 低头牵连肩线，不并报耸肩
        )
        for code, hit in zip(_CODES, fired):
            if hit:
                events.append(ActionEvent(code, self.cfg[code]["text"], float(ts_ms)))
        return events

    def reset(self) -> None:
        """清空全部触发/武装状态（换会话或迁移后调用）。"""
        self._st = {c: {"hold": None, "last": None, "fired": False, "clear": None, "corr": None}
                    for c in _CODES}

    # ---- 四条规则 ----

    @staticmethod
    def _pitch_deg(pts: np.ndarray) -> float:
        """俯仰角：鼻尖相对耳线的下坠量 vs 双耳横宽（抬头为负、低头增大，与距离/耸肩无关）。"""
        ear_mid_y = (pts[L_EAR, 1] + pts[R_EAR, 1]) / 2.0
        ear_w = max(abs(pts[R_EAR, 0] - pts[L_EAR, 0]), 0.05)  # 宽度下限防除零
        return math.degrees(math.atan2(pts[NOSE, 1] - ear_mid_y, ear_w))

    @staticmethod
    def _seen(pts: np.ndarray, idxs: tuple[int, ...]) -> bool:
        """关键点可见度下限：被遮挡/出画的点不可信，判 False 交由 gap 容忍恢复。"""
        return all(float(pts[i, 3]) >= 0.5 for i in idxs)

    def _head_down(self, pts: np.ndarray, ts: float) -> bool:
        c = self.cfg["head_down"]
        cond = self._seen(pts, (NOSE, L_EAR, R_EAR)) and self._pitch_deg(pts) > c["pitch_deg"]
        return self._tick("head_down", cond, ts, c["hold_ms"])

    def _hand_face(self, pts: np.ndarray, ts: float) -> bool:
        c = self.cfg["hand_face"]
        if not self._seen(pts, (NOSE,)):  # 只校验面部锚点；腕被遮挡≈手贴脸，恰是抓痒
            return self._tick("hand_face", False, ts, c["hold_ms"])
        nx, ny = pts[NOSE, 0], pts[NOSE, 1]
        # 距离制：不要求腕点真的盖住面部——靠近（脸颊/下巴/头顶抓痒）即算
        cond = any(
            ((pts[w, 0] - nx) ** 2 + (pts[w, 1] - ny) ** 2) ** 0.5 <= c["radius"]
            for w in (L_WRIST, R_WRIST)
        )
        return self._tick("hand_face", cond, ts, c["hold_ms"])

    def _side_turn(self, pts: np.ndarray, ts: float) -> bool:
        c = self.cfg["side_turn"]
        if not self._seen(pts, (L_SHOULDER, R_SHOULDER)):
            return self._tick("side_turn", False, ts, c["hold_ms"])
        x = (pts[L_SHOULDER, 0] + pts[R_SHOULDER, 0]) / 2.0
        cond = x < c["x_low"] or x > c["x_high"]
        return self._tick("side_turn", cond, ts, c["hold_ms"])

    def _shoulder_raise(self, pts: np.ndarray, ts: float, suppress: bool = False) -> bool:
        c = self.cfg["shoulder_raise"]
        if not self._seen(pts, (MOUTH, L_SHOULDER, R_SHOULDER)):
            return self._tick("shoulder_raise", False, ts, c["hold_ms"])
        mouth_y = pts[MOUTH, 1]
        face = abs(pts[NOSE, 1] - mouth_y)
        # 肩在嘴下方且距嘴不足 face_k 个脸尺（= 肩耸起来了）；嘴高过肩属低头，归 head_down 管
        cond = any(
            0.0 <= pts[sh, 1] - mouth_y < face * c["face_k"]
            for sh in (L_SHOULDER, R_SHOULDER)
        )
        return self._tick("shoulder_raise", cond and not suppress, ts, c["hold_ms"])

    # ---- 边沿触发状态机（默认无冷却；确认窗容忍 ≤gap 的关键点毛刺） ----

    def _tick(self, code: str, cond: bool, ts: float, hold_ms: float) -> bool:
        st = self._st[code]
        gap = self.cfg["gap_ms"]
        if st["fired"]:
            if not cond:
                # 违规消失持续 clear_ms（默认 0=立即）才重新武装；corr 从改正首帧起算
                if st["corr"] is None:
                    st["corr"] = ts
                if ts - st["corr"] >= self.cfg["clear_ms"]:
                    st["fired"] = False
                    st["corr"] = None
                    st["clear"] = None
                    st["hold"] = None
                    st["last"] = None
                return False
            st["corr"] = None  # 违规又出现 → 改正中断
            # 持续违规：每 repeat_ms 重报一次（否则考生以为已经没事）
            if ts - st["clear"] >= self.cfg["repeat_ms"]:
                st["clear"] = ts
                return True
            return False
        if cond:
            # 毛刺容忍：距上次违规帧 ≤ gap 视为同一段违规，窗口不清零（修复：挠头时
            # 关键点抖动反复清窗 → 重报严重滞后）
            if st["hold"] is None or ts - st["last"] > gap:
                st["hold"] = ts
            st["last"] = ts
            if ts - st["hold"] >= hold_ms:
                st["fired"] = True
                st["hold"] = None
                st["clear"] = ts
                return True
            return False
        if st["hold"] is not None and ts - st["last"] > gap:
            st["hold"] = None  # 间隙超过 gap：这段违规作废，下次重新计窗
        return False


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
