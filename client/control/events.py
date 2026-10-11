"""EventRules — 事件规则引擎（T7）：阈值 × 持续窗 × 上升沿，恢复对同表（§4.1）。

- 迟滞边界按 D4 裁决定案：L0↔L1 降<6.5 / 升>8；L1↔L2 1.2/4（定稿）；L2↔L3 0.15/0.5。
- 每条规则维护 held_since（连续成立起点）+ latch（已触发）：成立满持续窗触发一次并
  置 latch；条件失效即复位（rising edge）。EV_BACKLOG 恢复（<1 帧持 5s）仅复位 latch。
- 同 tick 多事件按 PRIORITY 出队，余者留 pending（§4.1 优先级序）。
- restrictions()：DEV 过载限制位（rule_shell 仲裁与 FSM 共享）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel


class Thresholds(BaseModel):
    """[controlplane.thresholds] 直映射；「待校准」由 Part B 回填，定稿值不得擅改。"""

    rtt_up_ms: float = 200.0            # 待校准
    rtt_down_ms: float = 80.0
    rtt_hold_down_s: float = 5.0        # EV_RTT_UP 持续窗
    rtt_hold_up_s: float = 10.0         # EV_RTT_DOWN 持续窗
    bw_l0_down: float = 6.5             # D4 定案（L0 实测 ≈5.5）
    bw_l0_up: float = 8.0               # D4 定案
    bw_l1_down: float = 1.2             # 定稿
    bw_l1_up: float = 4.0               # 定稿
    bw_l2_down: float = 0.15            # 待校准
    bw_l2_up: float = 0.5               # 待校准
    bw_hold_s: float = 10.0
    backlog_frames: int = 3             # 定稿
    backlog_bytes: int = 262144         # 定稿（256KB）
    backlog_hold_s: float = 1.0         # 定稿
    backlog_recover_frames: int = 1
    backlog_recover_hold_s: float = 5.0
    fps_min: float = 18.0               # 待校准
    fps_max: float = 26.0
    fps_hold_down_s: float = 3.0
    fps_hold_up_s: float = 10.0
    rtf_max: float = 0.9
    rtf_p95_max: float = 1.0            # 立即触发（零持续窗）
    rtf_min: float = 0.5
    rtf_hold_down_s: float = 5.0
    rtf_hold_up_s: float = 30.0
    laya_max_ms: float = 500.0          # 待校准
    laya_min_ms: float = 200.0
    laya_hold_down_n: int = 3
    laya_hold_up_n: int = 10
    svr_overload_hold_s: float = 5.0    # 待校准
    svr_backlog_bytes: int = 262144


BW_DOWN_BOUND = {"L0": "bw_l0_down", "L1": "bw_l1_down", "L2": "bw_l2_down"}
BW_UP_BOUND = {"L1": "bw_l1_up", "L2": "bw_l2_up", "L3": "bw_l2_up"}  # L3 升界=0.5；L0 无上界
# L3 的升界复用 bw_l2_up（>0.5 → L2），L1 升界=bw_l0_up（>8 → L0）——见 _bw_upper()


@dataclass
class SignalSample:
    """每 tick 由 SignalHub 采样（None=信号缺失 → 对应规则休眠）。"""

    now_s: float
    rtt_ms: float | None = None
    bw_mbps: float | None = None
    backlog_frames: int | None = None
    backlog_bytes: int | None = None
    fps: float | None = None
    rtf_ewma: float | None = None
    rtf_p95: float | None = None
    laya_ms: float | None = None
    laya_over_streak: int = 0
    laya_under_streak: int = 0
    pose_svr_ms: float | None = None
    laya_svr_ms: float | None = None
    svr_backlog_bytes: int | None = None


EventId = str  # "EV_BW_DOWN"|"EV_BACKLOG"|"EV_BW_UP"|"EV_RTT_UP"|"EV_RTT_DOWN"
#               | "EV_DEV_OVERLOAD:pose|asr|score" | "EV_DEV_RECOVER:pose|asr|score" | "EV_SVR_OVERLOAD"

BRANCHES = ("pose", "asr", "score")


class _Rule:
    __slots__ = ("held_since", "latched", "alt_held_since")

    def __init__(self) -> None:
        self.held_since: float | None = None
        self.latched = False
        self.alt_held_since: float | None = None  # OR 复合条件第二支（asr p95 立即型单独处理）

    def reset(self) -> None:
        self.held_since = None
        self.latched = False


class EventRules:
    PRIORITY: tuple[str, ...] = (
        "EV_BACKLOG", "EV_BW_DOWN",
        "EV_DEV_OVERLOAD:asr", "EV_DEV_OVERLOAD:score", "EV_DEV_OVERLOAD:pose",
        "EV_RTT_UP", "EV_SVR_OVERLOAD", "EV_BW_UP", "EV_RTT_DOWN",
        "EV_DEV_RECOVER:asr", "EV_DEV_RECOVER:score", "EV_DEV_RECOVER:pose",
    )

    def __init__(self, th: Thresholds, tier_provider: Callable[[], str], *,
                 svr_pose_baseline_ms: float = 0.0) -> None:
        self._th = th
        self._tier = tier_provider
        self._svr_pose_baseline_ms = svr_pose_baseline_ms
        self._rules: dict[str, _Rule] = {e: _Rule() for e in self.PRIORITY}
        self._pending: list[str] = []
        self._restrictions: dict[str, str | None] = dict.fromkeys(BRANCHES)
        self._backlog_ok_since: float | None = None  # EV_BACKLOG 恢复（仅复位 latch）

    # ---- 阈值映射 ----

    def _bw_lower(self, tier: str) -> float | None:
        key = BW_DOWN_BOUND.get(tier)
        return float(getattr(self._th, key)) if key else None

    def _bw_upper(self, tier: str) -> float | None:
        if tier == "L1":
            return self._th.bw_l0_up   # >8 → L0（D4）
        if tier == "L2":
            return self._th.bw_l1_up   # >4 → L1
        if tier == "L3":
            return self._th.bw_l2_up   # >0.5 → L2
        return None  # L0 无上界

    # ---- 主入口 ----

    def update(self, s: SignalSample) -> None:
        th = self._th
        now = s.now_s

        def hold(rule_id: str, cond: bool, window_s: float) -> None:
            r = self._rules[rule_id]
            if cond:
                if r.held_since is None:
                    r.held_since = now
                if not r.latched and now - r.held_since >= window_s:
                    r.latched = True
                    self._pending.append(rule_id)
            else:
                r.reset()

        # EV_BACKLOG（抢占信号；恢复仅复位 latch）
        bl_cond = ((s.backlog_frames is not None and s.backlog_frames >= th.backlog_frames)
                   or (s.backlog_bytes is not None and s.backlog_bytes >= th.backlog_bytes))
        hold("EV_BACKLOG", bl_cond, th.backlog_hold_s)
        if s.backlog_frames is not None and s.backlog_frames < th.backlog_recover_frames:
            if self._backlog_ok_since is None:
                self._backlog_ok_since = now
            if now - self._backlog_ok_since >= th.backlog_recover_hold_s:
                self._rules["EV_BACKLOG"].latched = False
                self._backlog_ok_since = None
        else:
            self._backlog_ok_since = None

        # 带宽迟滞对
        tier = self._tier()
        lo = self._bw_lower(tier)
        up = self._bw_upper(tier)
        hold("EV_BW_DOWN", s.bw_mbps is not None and lo is not None and s.bw_mbps < lo,
             th.bw_hold_s)
        hold("EV_BW_UP", s.bw_mbps is not None and up is not None and s.bw_mbps > up,
             th.bw_hold_s)

        # RTT 对
        hold("EV_RTT_UP", s.rtt_ms is not None and s.rtt_ms > th.rtt_up_ms, th.rtt_hold_down_s)
        hold("EV_RTT_DOWN", s.rtt_ms is not None and s.rtt_ms < th.rtt_down_ms, th.rtt_hold_up_s)

        # DEV 过载/恢复（弱PC 效果信号；overload 判定只用效果信号，不用 CPU%）
        fps_cond = s.fps is not None and s.fps < th.fps_min
        hold("EV_DEV_OVERLOAD:pose", fps_cond, th.fps_hold_down_s)
        hold("EV_DEV_RECOVER:pose", s.fps is not None and s.fps > th.fps_max, th.fps_hold_up_s)
        asr_cond = s.rtf_ewma is not None and s.rtf_ewma > th.rtf_max
        hold("EV_DEV_OVERLOAD:asr", asr_cond, th.rtf_hold_down_s)
        if s.rtf_p95 is not None and s.rtf_p95 > th.rtf_p95_max:  # 立即型零持续窗
            r = self._rules["EV_DEV_OVERLOAD:asr"]
            if not r.latched:
                r.latched = True
                r.held_since = None
                self._pending.append("EV_DEV_OVERLOAD:asr")
        hold("EV_DEV_RECOVER:asr", s.rtf_ewma is not None and s.rtf_ewma < th.rtf_min,
             th.rtf_hold_up_s)
        hold("EV_DEV_OVERLOAD:score",
             s.laya_ms is not None and s.laya_over_streak >= th.laya_hold_down_n, 0.0)
        hold("EV_DEV_RECOVER:score",
             s.laya_ms is not None and s.laya_under_streak >= th.laya_hold_up_n, 0.0)

        # SVR 过载（强PC：2×基线 / laya>500 / 网关积压>256KB，任一，持 5s）
        svr = (self._svr_pose_baseline_ms > 0 and s.pose_svr_ms is not None
               and s.pose_svr_ms > 2 * self._svr_pose_baseline_ms) \
            or (s.laya_svr_ms is not None and s.laya_svr_ms > th.laya_max_ms) \
            or (s.svr_backlog_bytes is not None and s.svr_backlog_bytes > th.svr_backlog_bytes)
        hold("EV_SVR_OVERLOAD", svr, th.svr_overload_hold_s)

        # 限制位维护：过载置位 / 恢复清位（latch 边沿驱动一次）
        for b in BRANCHES:
            if self._rules[f"EV_DEV_OVERLOAD:{b}"].latched and self._restrictions[b] is None:
                self._restrictions[b] = "overload"
            if self._rules[f"EV_DEV_RECOVER:{b}"].latched:
                if self._restrictions[b] is not None:
                    self._restrictions[b] = None
                self._rules[f"EV_DEV_RECOVER:{b}"].latched = False  # 恢复位不保 latch
                # 但恢复事件仍保留在 pending 里供 FSM 消费

    # ---- 出队 ----

    def poll_rising_edges(self) -> EventId | None:
        """按优先级出队最高者；余者留 pending。"""
        for e in self.PRIORITY:
            if e in self._pending:
                self._pending.remove(e)
                return e
        return None

    def pending(self) -> list[EventId]:
        return list(self._pending)

    def clear_pending(self) -> None:
        self._pending.clear()

    def restrictions(self) -> dict[str, str | None]:
        return dict(self._restrictions)
