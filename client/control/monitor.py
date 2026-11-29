"""SignalHub — 信号聚合（rtt/bw/backlog/pose_fps/asr_rtf/score_laya + host cpu/mem/battery；
宿主 = client 进程，本地直喂不过网，host 数据亦含 server 侧回灌）；snapshot() 为决策器评估入口，R_bps 由 placement 确定性导出。
R_bps 数值单点 = common/costmodel/params.py（勿复述）；laya streak 阈值经 Thresholds 注入（与 EventRules 同一实例）。"""

from __future__ import annotations

import threading
from typing import Any, Callable

from common.costmodel.params import asr_r_mbps, pose_r_mbps
from common.costmodel.solver import BranchLoad, MonitorSnapshot
from common.schema.telemetry import TelemetryEvent
from common.telemetry import Ewma, RateWindow
from .events import Thresholds
from common.util.clock import MonoClock

FRESH_MS = 5000.0  # 遥测新鲜度（超过视为无数据，BranchLoad 回落 0 → solver 用 params 内置）



def r_bps(branch: str, placement: Any) -> float:
    if placement is None:
        return 0.0
    asg = placement.assignments.get(branch)
    if asg is None:
        return 0.0
    if branch == "pose":
        return pose_r_mbps(asg.side, asg.tier) * 1e6
    if branch == "asr":
        return asr_r_mbps(asg.side) * 1e6
    return 0.0


class _SideVal:
    """单支路单侧的 EWMA + 新鲜度。"""

    __slots__ = ("ewma", "ts_ms")

    def __init__(self) -> None:
        self.ewma: Ewma = Ewma(0.2)
        self.ts_ms: float | None = None

    def feed(self, x: float, now_ms: float) -> None:
        self.ewma.update(x)
        self.ts_ms = now_ms

    def get(self, now_ms: float) -> float | None:
        if self.ts_ms is None or now_ms - self.ts_ms > FRESH_MS:
            return None
        return self.ewma.value


class SignalHub:
    def __init__(self, heartbeat_timeout_s: float = 3.0,
                 placement_provider: Callable[[], Any] | None = None, *,
                 clock: MonoClock | None = None,
                 thresholds: Thresholds | None = None) -> None:
        self._hb_timeout_s = heartbeat_timeout_s
        self._placement = placement_provider
        self._clock = clock or MonoClock()
        self._th = thresholds or Thresholds()  # laya streak 阈值唯一来源
        self._rtt_ctrl = Ewma(0.2)
        self._rtt_data = Ewma(0.2)
        self._bw = Ewma(0.3)
        self._miss = 0
        self._ws_up = False
        self._linked_once = False
        self._last_pong_ms: float | None = None
        self._dead = False
        self._alive_pending = False
        self._backlog: dict[str, tuple[int, int, float]] = {}  # side → (frames, bytes, ts)
        self._fps = Ewma(0.2)
        self._fps_ts: float | None = None
        self._pose_infer: dict[str, _SideVal] = {"client": _SideVal(), "server": _SideVal()}
        self._rtf: dict[str, dict] = {}  # side → {ewma, p95, ts}
        self._score_infer: dict[str, _SideVal] = {"client": _SideVal(), "server": _SideVal()}
        self._laya_over = 0
        self._laya_under = 0
        self._host: dict[str, tuple[float, float]] = {}  # kind → (value, ts)
        self._probe_passive = 0.0
        # 遥测多线程并发（数据面泵 + 探测回调）→ 计数/时间窗更新需互斥
        self._lock = threading.Lock()
        self._emitter: Callable[[str, dict], None] | None = None
        self._last_rtt_emit = 0.0

    # ---- 装配 ----

    def attach_emitter(self, fn: Callable[[str, dict], None]) -> None:
        """1s 聚合 net.rtt_ms 事件的出口（FSM tick 驱动）。"""
        self._emitter = fn

    # ---- 心跳（控制面源） ----

    def on_pong(self, rtt_ms: float) -> None:
        now = self._clock.now_ms()
        if rtt_ms > 1000.0:
            self.on_ping_miss()
            return
        self._rtt_ctrl.update(rtt_ms)
        self._miss = 0
        self._last_pong_ms = now
        if self._dead:
            self._alive_pending = True  # 判死后首个有效 pong：恢复评估触发位（读取即消费）
        self._dead = False

    def on_ping_miss(self) -> None:
        self._miss += 1

    def on_control_ws(self, up: bool) -> None:
        self._ws_up = up
        if up:
            self._linked_once = True
        else:
            self._alive_pending = False

    # ---- 探测（数据面源） ----

    def on_rtt_data(self, rtt_ms: float) -> None:
        if 0 < rtt_ms <= 1000.0:
            self._rtt_data.update(rtt_ms)

    def on_probe(self, burst_mbps: float | None, passive_mbps: float | None,
                 fresh: bool) -> None:
        if fresh and burst_mbps is not None:
            self._bw.update(burst_mbps)
        if passive_mbps is not None:
            self._probe_passive = passive_mbps

    # ---- 遥测入口 ----

    def on_telemetry(self, ev: TelemetryEvent) -> None:
        now = ev.ts_ms
        v = ev.value
        if not isinstance(v, dict):
            v = {"value": v}
        kind = ev.kind
        with self._lock:  # 多线程遥测源并发更新计数/时间窗
            if kind == "ws.backlog_bytes":
                self._backlog[ev.side] = (int(v.get("frames_max", 0)),
                                          int(v.get("bytes_max", 0)), now)
            elif kind == "pose.fps":
                self._fps.update(float(v.get("fps", 0.0)))
                self._fps_ts = now
            elif kind == "pose.infer_ms":
                self._pose_infer[ev.side].feed(float(v.get("infer_ms", 0.0)), now)
            elif kind == "asr.rtf":
                s = self._rtf.setdefault(ev.side, {"ewma": Ewma(0.2),
                                                   "p95": RateWindow(cap=20), "ts": None})
                s["ewma"].update(float(v.get("rtf_ewma", v.get("rtf_last", 0.0))))
                if "rtf_last" in v:
                    s["p95"].push(float(v["rtf_last"]), now / 1000.0)
                s["ts"] = now
            elif kind == "score.infer_ms":
                ms = float(v.get("infer_ms", 0.0))
                self._score_infer[ev.side].feed(ms, now)
                if ev.side == self._active_side("score"):
                    self._laya_over = self._laya_over + 1 if ms > self._th.laya_max_ms else 0
                    self._laya_under = self._laya_under + 1 if ms < self._th.laya_min_ms else 0
            elif kind == "net.rtt_ms":
                rd = v.get("rtt_data_ms")
                if rd is not None:
                    self.on_rtt_data(float(rd))
            elif kind in ("host.cpu_pct", "host.mem_pct", "host.net_bps", "host.battery_pct"):
                self._host[kind] = (float(v.get("value", 0.0)), now)

    def _active_side(self, branch: str) -> str | None:
        if self._placement is None:
            return None
        try:
            asg = self._placement().assignments[branch]
            return asg.side
        except Exception:
            return None

    def asr_active_side(self) -> str | None:
        """asr 当前生效侧（供决策采样：限制位方向 overload@side 的来源）。"""
        return self._active_side("asr")

    # ---- 心跳判定（EV_SVR_DEAD 判据：client 观测 server 活性） ----

    @property
    def heartbeat_dead(self) -> bool:
        if self._dead:
            return True
        if self._miss >= 3:
            self._dead = True
            return True
        if self._linked_once and not self._ws_up:
            return True
        if self._last_pong_ms is not None:
            if (self._clock.now_ms() - self._last_pong_ms) > self._hb_timeout_s * 1000.0:
                self._dead = True
                return True
        return False

    @property
    def heartbeat_alive(self) -> bool:
        """断链后重新收到有效 pong（恢复评估的触发沿）；读取即消费（一次性边沿）。"""
        v = self._alive_pending
        self._alive_pending = False
        return v

    # ---- 查询 ----

    def rtt_ctrl_ewma(self) -> float | None:
        return self._rtt_ctrl.value

    def rtt_data_ewma(self) -> float | None:
        return self._rtt_data.value

    def rtt_ewma(self) -> float | None:
        """rtt 双源（控制面/数据面）取 max（任一源缺失取另一源）。"""
        vals = [x for x in (self._rtt_ctrl.value, self._rtt_data.value) if x is not None]
        return max(vals) if vals else None

    def bw_ewma(self) -> float | None:
        return self._bw.value

    def bw_effective(self) -> float | None:
        """有效带宽 = burst 探测 EWMA（容量口径）；无 fresh burst → None，无测量不决策。
        passive 发送速率是媒体占用量不是链路容量（回环恒 ≈0.05），作带宽会把自动档钉死全本地。"""
        return self._bw.value

    def fps(self) -> float | None:
        if self._active_side("pose") != "client":
            return None  # 姿态不在弱PC：fps 过载规则休眠
        if self._fps_ts is None or self._clock.now_ms() - self._fps_ts > FRESH_MS:
            return None
        return self._fps.value

    def rtf(self) -> tuple[float | None, float | None]:
        side = self._active_side("asr")
        s = self._rtf.get(side) if side else None
        if s is None or s["ts"] is None or self._clock.now_ms() - s["ts"] > FRESH_MS:
            return None, None
        p95 = None
        try:
            p95 = s["p95"].quantile(0.95)
        except ValueError:
            pass
        return s["ewma"].value, p95

    def laya(self) -> tuple[float | None, int, int]:
        side = self._active_side("score")
        v = self._score_infer.get(side) if side else None
        ms = v.get(self._clock.now_ms()) if v else None
        return ms, self._laya_over, self._laya_under

    def server_pose_ms(self) -> float | None:
        return self._pose_infer["server"].get(self._clock.now_ms())

    def server_score_ms(self) -> float | None:
        return self._score_infer["server"].get(self._clock.now_ms())

    def server_backlog_bytes(self) -> int | None:
        b = self._backlog.get("server")
        if b and self._clock.now_ms() - b[2] <= FRESH_MS:
            return b[1]
        return None

    def _host_get(self, kind: str) -> float | None:
        """host.* 信号查询（5s 新鲜度，惯例同其余信号；数据源含 server 侧回灌）。"""
        kv = self._host.get(kind)
        if kv is None or self._clock.now_ms() - kv[1] > FRESH_MS:
            return None
        return kv[0]

    def host_cpu(self) -> float | None:
        return self._host_get("host.cpu_pct")

    def host_mem(self) -> float | None:
        return self._host_get("host.mem_pct")

    def host_bat(self) -> float | None:
        return self._host_get("host.battery_pct")

    def backlog(self) -> tuple[int, int] | None:
        """主信号=client；副=server；取 5s 内新鲜的 (frames, bytes)。"""
        now = self._clock.now_ms()
        best: tuple[int, int] | None = None
        for side in ("client", "server"):
            b = self._backlog.get(side)
            if b and now - b[2] <= FRESH_MS:
                if best is None or (b[0], b[1]) > best:
                    best = (b[0], b[1])
        return best

    # ---- 快照（决策器评估入口） ----

    def snapshot(self) -> MonitorSnapshot:
        placement = self._placement() if self._placement else None
        now = self._clock.now_ms()
        pose_c = self._pose_infer["client"].get(now)
        pose_s = self._pose_infer["server"].get(now)
        score_c = self._score_infer["client"].get(now)
        score_s = self._score_infer["server"].get(now)
        asr_c = self._rtf.get("client")
        asr_s = self._rtf.get("server")

        def asr_ms(s: dict | None) -> float:
            if s and s["ts"] is not None and now - s["ts"] <= FRESH_MS \
                    and s["ewma"].value is not None:
                return s["ewma"].value * 1000.0
            return 0.0

        bl = self.backlog()
        return MonitorSnapshot(
            rtt_ewma_ms=self.rtt_ewma() or 0.0,
            bw_ewma_mbps=self.bw_effective(),
            backlog_bytes=bl[1] if bl else 0,
            branch={
                "pose": BranchLoad(L_local_ms=pose_c or 0.0, L_remote_ms=pose_s or 0.0,
                                   R_bps=r_bps("pose", placement)),
                "asr": BranchLoad(L_local_ms=asr_ms(asr_c), L_remote_ms=asr_ms(asr_s),
                                  R_bps=r_bps("asr", placement)),
                "score": BranchLoad(L_local_ms=score_c or 0.0, L_remote_ms=score_s or 0.0,
                                    R_bps=r_bps("score", placement)),
            },
        )

    # ---- 1s 聚合发射（FSM tick 驱动） ----

    def maybe_emit_rtt(self, now_ms: float) -> None:
        if self._emitter is None or now_ms - self._last_rtt_emit < 1000.0:
            return
        self._last_rtt_emit = now_ms
        self._emitter("net.rtt_ms", {
            "rtt_ctrl_ms": round(self._rtt_ctrl.value, 3) if self._rtt_ctrl.value else None,
            "rtt_data_ms": round(self._rtt_data.value, 3) if self._rtt_data.value else None,
            "ewma_ms": round(self.rtt_ewma(), 3) if self.rtt_ewma() else None,
            "miss_streak": self._miss,
        })
