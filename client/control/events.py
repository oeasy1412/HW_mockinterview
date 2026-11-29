"""EventRules — 事件规则引擎：阈值 × 持续窗 × 上升沿，恢复对同表。
每规则 held_since+latch（成立满窗触发一次，条件失效复位）；同 tick 多事件按 PRIORITY 出队余者 pending；restrictions() 为 rule_shell 仲裁与 FSM 共享的过载限制位。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel


class Thresholds(BaseModel):
    """[control.thresholds] 直映射（client toml）；「待校准」阈值由实验回填，定稿值不得擅改。"""

    rtt_up_ms: float = 200.0            # 待校准
    rtt_down_ms: float = 80.0
    rtt_hold_down_s: float = 5.0        # EV_RTT_UP 持续窗
    rtt_hold_up_s: float = 10.0         # EV_RTT_DOWN 持续窗
    bw_l0_down: float = 6.5             # 定稿（L0 实测 ≈5.5）
    bw_l0_up: float = 8.0               # 定稿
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
    fps_max: float = 22.0               # 恢复阈值：与 18 之间留足迟滞带，防 fps 边界抖动反复换模型
    fps_hold_down_s: float = 10.0      # 降档持续窗
    fps_hold_up_s: float = 30.0         # 升档持续窗：持续 30s 富余才升回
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
    host_cpu_over_pct: float = 85.0     # EV_HOST_OVERLOAD 触发阈（任务书表 5：CPU/内存负载过高）
    host_cpu_recover_pct: float = 70.0  # 迟滞恢复阈
    host_cpu_hold_down_s: float = 10.0  # 触发持续窗
    host_cpu_hold_up_s: float = 30.0    # 恢复持续窗
    bat_low_pct: float = 20.0           # EV_BAT_LOW 触发阈（任务书表 5：电量偏低）
    bat_recover_pct: float = 30.0       # 迟滞恢复阈
    bat_hold_down_s: float = 10.0       # 触发持续窗
    bat_hold_up_s: float = 30.0         # 恢复持续窗


BW_DOWN_BOUND = {"L0": "bw_l0_down", "L1": "bw_l1_down", "L2": "bw_l2_down"}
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
    asr_side: str | None = None  # 采样时 asr 生效侧（限制位方向 overload@side 的来源）
    cpu_pct: float | None = None  # 主机 CPU 负载（None=无数据 → host_overload 规则休眠）
    mem_pct: float | None = None  # 主机内存负载
    bat_pct: float | None = None  # 电池电量（None=无电池 → bat_low 规则休眠）


EventId = str  # "EV_BW_DOWN"|"EV_BACKLOG"|"EV_BW_UP"|"EV_RTT_UP"|"EV_RTT_DOWN"
#               | "EV_DEV_OVERLOAD:pose|asr|score" | "EV_DEV_RECOVER:pose|asr|score" | "EV_SVR_OVERLOAD"

BRANCHES = ("pose", "asr", "score")


class _Rule:
    __slots__ = ("held_since", "latched")

    def __init__(self) -> None:
        self.held_since: float | None = None
        self.latched = False

    def reset(self) -> None:
        self.held_since = None
        self.latched = False


class EventRules:
    PRIORITY: tuple[str, ...] = (
        "EV_BACKLOG", "EV_BW_DOWN",
        "EV_DEV_OVERLOAD:asr", "EV_DEV_OVERLOAD:score", "EV_DEV_OVERLOAD:pose",
        "EV_HOST_OVERLOAD", "EV_BAT_LOW",
        "EV_RTT_UP", "EV_SVR_OVERLOAD", "EV_BW_UP", "EV_RTT_DOWN",
        "EV_DEV_RECOVER:asr", "EV_DEV_RECOVER:score", "EV_DEV_RECOVER:pose",
        "EV_HOST_RECOVER", "EV_BAT_RECOVER",
    )

    # 非 branch 限制位键（host/battery 规则写此两位，rule_shell 仲裁读取；与支路位共享 restrictions 表）
    HOST_KEYS = ("host_overload", "bat_low")

    def __init__(self, th: Thresholds, tier_provider: Callable[[], str], *,
                 svr_pose_baseline_ms: float = 0.0) -> None:
        self._th = th
        self._tier = tier_provider
        self._svr_pose_baseline_ms = svr_pose_baseline_ms
        self._rules: dict[str, _Rule] = {e: _Rule() for e in self.PRIORITY}
        self._pending: list[str] = []
        self._restrictions: dict[str, str | None] = dict.fromkeys(
            (*BRANCHES, *self.HOST_KEYS))
        self._backlog_ok_since: float | None = None  # EV_BACKLOG 恢复（仅复位 latch）

    # ---- 阈值映射 ----

    def _bw_lower(self, tier: str) -> float | None:
        key = BW_DOWN_BOUND.get(tier)
        return float(getattr(self._th, key)) if key else None

    def _bw_upper(self, tier: str) -> float | None:
        if tier == "L1":
            return self._th.bw_l0_up   # >8 → L0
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

        # DEV 过载/恢复（效果信号判定，不用 CPU%；asr 的 RTF 采当前生效侧，位值带方向）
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

        # 主机负载（任务书表 5：CPU/内存负载过高 → 迁出本端；迟滞对，None=无数据休眠）
        hold("EV_HOST_OVERLOAD",
             s.cpu_pct is not None and s.cpu_pct > th.host_cpu_over_pct,
             th.host_cpu_hold_down_s)
        hold("EV_HOST_RECOVER",
             s.cpu_pct is not None and s.cpu_pct < th.host_cpu_recover_pct,
             th.host_cpu_hold_up_s)

        # 电量偏低（任务书表 5：低电 → 省电偏好远程；迟滞对，None=无电池休眠）
        hold("EV_BAT_LOW", s.bat_pct is not None and s.bat_pct < th.bat_low_pct,
             th.bat_hold_down_s)
        hold("EV_BAT_RECOVER", s.bat_pct is not None and s.bat_pct > th.bat_recover_pct,
             th.bat_hold_up_s)

        # 限制位维护：过载置位（asr 位带方向 overload@生效侧，仲裁据此定逃离方向）/ 恢复清位
        for b in BRANCHES:
            if self._rules[f"EV_DEV_OVERLOAD:{b}"].latched and self._restrictions[b] is None:
                self._restrictions[b] = (f"overload@{s.asr_side}"
                                         if b == "asr" and s.asr_side else "overload")
            if self._rules[f"EV_DEV_RECOVER:{b}"].latched:
                if self._restrictions[b] is not None:
                    self._restrictions[b] = None
                self._rules[f"EV_DEV_RECOVER:{b}"].reset()  # 恢复位不保 latch，清 held_since 防条件常态时反复触发
                # 但恢复事件仍保留在 pending 里供 FSM 消费

        # host/bat 限制位维护（与支路位同一张 restrictions 表；恢复对同迟滞惯例）
        if self._rules["EV_HOST_OVERLOAD"].latched:
            self._restrictions["host_overload"] = "host_overload"
        if self._rules["EV_HOST_RECOVER"].latched:
            self._restrictions["host_overload"] = None
            self._rules["EV_HOST_RECOVER"].reset()
        if self._rules["EV_BAT_LOW"].latched:
            self._restrictions["bat_low"] = "bat_low"
        if self._rules["EV_BAT_RECOVER"].latched:
            self._restrictions["bat_low"] = None
            self._rules["EV_BAT_RECOVER"].reset()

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
