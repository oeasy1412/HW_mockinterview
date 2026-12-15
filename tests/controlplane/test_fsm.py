"""决策器状态机单测：完整转移表 24 行参数化全覆盖 + 材化 + 配置段。
驱动模式：每行（当前态, 注入事件/ACK/命令, guard 值）→ step()/on_* → 断言下一态与动作副作用。"""

from __future__ import annotations

from typing import Any

import pytest

from client.control.decider import DecisionConfig, DecisionFSM, diff_placement
from client.control.events import EventRules, SignalSample, Thresholds
from client.control.monitor import SignalHub
from common.costmodel.solver import BranchLoad, BranchPlacement, MinCutSolution, MonitorSnapshot
from common.schema.placement import Assignment, PlacementConfig, Reason
from common.util.clock import MonoClock


class _Clock:
    def __init__(self) -> None:
        self.ms = 0.0

    def now_ms(self) -> float:
        return self.ms

    def wall_ms(self) -> float:
        return 1.7e12 + self.ms


def _placement(pose=("server", "c2"), asr="server", score="server", epoch=0, tier="L0"):
    return PlacementConfig(
        epoch=epoch, tier=tier,
        assignments={
            "pose": Assignment(side=pose[0], tier=pose[1],
                               params={"fps": 15} if pose[0] == "server" else {"fps": 30}),
            "asr": Assignment(side=asr, tier="paraformer-large-int8" if asr == "server"
                              else "zipformer-zh-14M-int8"),
            "score": Assignment(side=score, tier="laya-322M" if score == "server" else "rubric"),
        },
        reason=Reason.EV_PERIODIC, origin_ts_ms=0.0)


def _snap(bw: float = 10.0) -> MonitorSnapshot:
    return MonitorSnapshot(rtt_ewma_ms=40.0, bw_ewma_mbps=bw, backlog_bytes=0,
                           branch={"pose": BranchLoad(L_local_ms=15, L_remote_ms=8, R_bps=5.5e6),
                                   "asr": BranchLoad(L_local_ms=40, L_remote_ms=50, R_bps=0.024e6),
                                   "score": BranchLoad(L_local_ms=120, L_remote_ms=90, R_bps=0.0)})


def _sol(pose="server", asr="server", score="server") -> MinCutSolution:
    return MinCutSolution(bw_bps=10e6, params_version="test",
                          branches={b: BranchPlacement(branch=b, side=s, nodes={}, cut_cost_ms=1.0)
                                    for b, s in (("pose", pose), ("asr", asr), ("score", score))},
                          total_cost_ms=3.0)


class _Hub:
    """FSM 依赖的最小信号面（合成注入，不依赖真实 SignalHub）。"""

    def __init__(self) -> None:
        self.dead = False
        self._alive = False
        self._snap = _snap()
        self.laya_v = (120.0, 0, 0)
        self.rtf_v = (0.3, 0.5)
        self.fps_v = None
        self.bl = None

    @property
    def heartbeat_dead(self) -> bool:
        return self.dead

    @property
    def heartbeat_alive(self) -> bool:
        v = self._alive
        self._alive = False
        return v

    def set_alive(self) -> None:
        self._alive = True

    def snapshot(self):
        return self._snap

    def laya(self):
        return self.laya_v

    def rtf(self):
        return self.rtf_v

    def asr_active_side(self):
        return None

    def fps(self):
        return self.fps_v

    def backlog(self):
        return self.bl

    def server_pose_ms(self):
        return 8.0

    def server_score_ms(self):
        return 90.0

    def server_backlog_bytes(self):
        return 0

    def host_cpu(self):
        return None

    def host_mem(self):
        return None

    def host_bat(self):
        return None

    def rtt_ewma(self):
        return 40.0

    def bw_effective(self):
        return self._snap.bw_ewma_mbps

    def maybe_emit_rtt(self, now_ms):
        pass


class _Rules:
    """合成规则面：直接投递事件。"""

    def __init__(self, events: list | None = None):
        self.events = list(events or [])
        self._rest = {"pose": None, "asr": None, "score": None}

    def update(self, s: SignalSample) -> None:
        pass

    def poll_rising_edges(self):
        return self.events.pop(0) if self.events else None

    def pending(self):
        return list(self.events)

    def clear_pending(self):
        self.events.clear()

    def restrictions(self):
        return dict(self._rest)


class _Env:
    def __init__(self, solve=None, events=None):
        self.clock = _Clock()
        self.hub = _Hub()
        self.rules = _Rules(events)
        self.solve = solve or (lambda s: _sol())
        self.patches: list = []
        self.events: list = []
        self.fsm = DecisionFSM(
            self.hub, self.rules, self.solve,
            lambda cfg: self.patches.append(cfg),
            DecisionConfig(), emit_event=lambda k, v: self.events.append((k, v)),
            clock=self.clock)


def _to_evaluating(env: _Env, reason="EV_BW_DOWN"):
    """驱动进入 EVALUATING（模拟规则上升沿事件已入队）。"""
    env.fsm.pending_eval = reason
    env.fsm._enter("EVALUATING", reason)


# ---- 24 行逐行驱动 ----

def test_row1_stable_event_to_evaluating():
    env = _Env()
    env.rules.events.append("EV_BW_DOWN")
    env.fsm.step()
    assert env.fsm.state == "EVALUATING"
    assert ("decider.state", {"from": "STABLE", "to": "EVALUATING", "reason": "EV_BW_DOWN"}) in env.events


def test_row2_stable_periodic_to_evaluating():
    env = _Env()
    env.clock.ms = 5001.0  # 周期到期
    env.fsm.step()
    assert env.fsm.state == "EVALUATING"
    assert env.fsm.reason == "EV_PERIODIC"


def test_row3_stable_force_bypasses_everything():
    env = _Env()
    r = env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 0})
    assert r["ok"] and r["epoch"] == 1
    assert env.fsm.state == "SWITCHING"
    assert len(env.patches) == 1 and env.patches[0].epoch == 1
    assert env.patches[0].reason == Reason.EV_FORCE
    assert env.patches[0].assignments["pose"].side == "client"  # L2: pose 本地 c1
    env.fsm.on_ack({"epoch": 1, "ok": True, "applied_ms": 120.0})
    assert env.fsm.placement.assignments["pose"].side == "client"


def test_row4_stable_heartbeat_dead_to_failback():
    env = _Env()
    env.hub.dead = True
    env.fsm.step()
    assert env.fsm.state == "FAILBACK"
    assert env.fsm.reason == "EV_SVR_DEAD"


def test_row5_evaluating_empty_diff_back_to_stable():
    env = _Env(solve=lambda s: _sol())  # 与当前 L0 相同 → diff 空
    _to_evaluating(env)
    env.fsm.step()
    assert env.fsm.state == "STABLE"
    assert env.patches == []


def test_row6_evaluating_diff_no_cooldown_to_switching():
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()
    assert env.fsm.state == "SWITCHING"
    assert len(env.patches) == 1 and env.patches[0].epoch == 1
    assert env.fsm.patch["branches"] == ["pose"]


def test_patch_reason_strips_branch_suffix_from_dev_events():
    """回归踩坑：DEV 事件带分支后缀进 patch 须剥后缀取基名——曾因 Reason('EV_DEV_RECOVER:pose') 枚举化 ValueError 炸掉 FSM 线程、决策永久卡死。"""
    for ev, want in (("EV_DEV_RECOVER:pose", Reason.EV_DEV_RECOVER),
                     ("EV_DEV_OVERLOAD:asr", Reason.EV_DEV_OVERLOAD)):
        env = _Env(solve=lambda s: _sol(pose="client"))
        _to_evaluating(env, reason=ev)
        env.fsm.step()  # 修复前：此处抛 ValueError
        assert env.fsm.state == "SWITCHING"
        assert len(env.patches) == 1
        assert env.patches[0].reason is want


def test_row7_evaluating_diff_cooldown_suppressed():
    env = _Env(solve=lambda s: _sol(pose="client"))
    env.fsm.cooldowns["pose"] = env.clock.ms + 10_000.0
    _to_evaluating(env)
    env.fsm.step()
    assert env.fsm.state == "STABLE"
    assert env.fsm.suppressed_by == "pose"
    assert env.patches == []


def test_row8_evaluating_force_to_switching():
    env = _Env()
    _to_evaluating(env)
    env.fsm.on_command("FORCE_TIER", {"tier": "L1", "ttl_s": 0})
    assert env.fsm.state == "SWITCHING"
    assert env.patches[0].epoch == 1


def test_row9_evaluating_heartbeat_dead_to_failback():
    env = _Env()
    _to_evaluating(env)
    env.hub.dead = True
    env.fsm.step()
    assert env.fsm.state == "FAILBACK"


def test_row10_switching_all_ack_to_cooldown():
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()  # → SWITCHING, patch epoch=1
    env.fsm.on_ack({"epoch": 1, "ok": True, "applied_ms": 210.0,
                    "detail": {"pose": "crossfaded"}})
    assert env.fsm.state == "COOLDOWN"
    assert env.fsm.last_applied_ms == 210.0
    assert env.fsm.cooldowns["pose"] > env.clock.ms
    assert ("placement.changed", {"ok": True, "epoch": 1, "applied_ms": 210.0,
                                  "reason": "EV_BW_DOWN",
                                  "detail": {"pose": "crossfaded"}}) in env.events


def test_row11_switching_partial_ack_within_deadline_waits():
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()
    env.clock.ms += 500.0  # < 2s 死线
    env.fsm.step()
    assert env.fsm.state == "SWITCHING"


def test_row12_switching_deadline_retry0_resends_same_epoch():
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()
    n_patches = len(env.patches)
    env.clock.ms += 2001.0
    env.fsm.step()
    assert env.fsm.state == "SWITCHING"
    assert env.fsm.patch["retry"] == 1
    assert len(env.patches) == n_patches + 1  # 原样重发
    assert env.patches[-1].epoch == 1  # epoch 不变
    assert any(k == "decider.event" and v["event"] == "exec.ack.timeout"
               for k, v in env.events)


def test_row13_switching_deadline_retry1_to_failback():
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()
    env.fsm.patch["retry"] = 1
    env.clock.ms += 2001.0
    env.fsm.step()
    assert env.fsm.state == "FAILBACK"
    assert any(k == "decider.event" and v["event"] == "exec.fail"
               for k, v in env.events)


def test_row14_switching_heartbeat_dead_to_failback():
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()
    env.hub.dead = True
    env.fsm.step()
    assert env.fsm.state == "FAILBACK"


def test_row15_switching_new_force_overrides():
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()  # SWITCHING epoch=1
    env.fsm.on_command("FORCE_TIER", {"tier": "L3", "ttl_s": 0})
    assert env.fsm.state == "SWITCHING"
    assert env.fsm.epoch == 2  # 新 epoch 覆盖
    assert env.patches[-1].epoch == 2


def test_row16_cooldown_all_expired_to_stable():
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()
    env.fsm.on_ack({"epoch": 1, "ok": True, "applied_ms": 100.0})
    assert env.fsm.state == "COOLDOWN"
    env.clock.ms += 30_001.0
    env.fsm.periodic_last_ms = env.clock.ms  # 抑制周期评估，专测冷却到期
    env.fsm.step()
    assert env.fsm.state == "STABLE"
    assert env.fsm.cooldowns == {}


def test_row17_cooldown_partial_stays():
    env = _Env(solve=lambda s: _sol(pose="client", asr="client"))
    _to_evaluating(env)
    env.fsm.step()
    env.fsm.on_ack({"epoch": 1, "ok": True, "applied_ms": 100.0})
    env.fsm.cooldowns["asr"] = env.clock.ms + 999_999.0  # 人为拉长一支
    env.clock.ms += 10_001.0
    env.fsm.periodic_last_ms = env.clock.ms  # 抑制周期评估，专测冷却到期
    env.fsm.step()
    assert env.fsm.state == "COOLDOWN"  # 仍有冷却中


def test_row18_cooldown_event_to_evaluating():
    env = _Env()
    env.fsm._enter("COOLDOWN", "EV_BW_DOWN")
    env.fsm.cooldowns["pose"] = env.clock.ms + 5_000.0
    env.rules.events.append("EV_RTT_UP")
    env.fsm.step()
    assert env.fsm.state == "EVALUATING"  # 冷却不锁评估


def test_row19_cooldown_periodic_to_evaluating():
    env = _Env()
    env.fsm._enter("COOLDOWN", "EV_BW_DOWN")
    env.clock.ms = 5001.0
    env.fsm.step()
    assert env.fsm.state == "EVALUATING"
    assert env.fsm.reason == "EV_PERIODIC"


def test_row20_cooldown_force_bypasses_cooldown():
    env = _Env()
    env.fsm._enter("COOLDOWN", "EV_BW_DOWN")
    env.fsm.cooldowns["pose"] = env.clock.ms + 5_000.0
    env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 0})  # 与现状 L0 有真实 diff
    assert env.fsm.state == "SWITCHING"  # 强制旁路冷却


def test_row21_cooldown_heartbeat_dead_to_failback():
    env = _Env()
    env.fsm._enter("COOLDOWN", "EV_BW_DOWN")
    env.hub.dead = True
    env.fsm.step()
    assert env.fsm.state == "FAILBACK"  # 冷却不锁安全阀


def test_row22_failback_hello_ack_to_cooldown_long():
    env = _Env()
    env.fsm._enter("FAILBACK", "EV_SVR_DEAD")
    env.fsm.on_hello_ack({"epoch": 0x8000_0005})
    assert env.fsm.state == "COOLDOWN"
    assert env.fsm.epoch == 0x8000_0005  # merge_epoch=max 采纳高段
    for dl in env.fsm.cooldowns.values():
        assert dl >= env.clock.ms + 29_000.0  # 30s 长冷却
    assert env.fsm.recovery_eval


def test_row23_failback_heartbeat_alive_to_evaluating():
    env = _Env()
    env.fsm._enter("FAILBACK", "EV_SVR_DEAD")
    env.hub.set_alive()
    env.fsm.step()
    assert env.fsm.state == "EVALUATING"
    assert env.fsm.recovery_eval  # 恢复评估旁路一次冷却


def test_row24_failback_force_to_switching():
    env = _Env()
    env.fsm._enter("FAILBACK", "EV_SVR_DEAD")
    r = env.fsm.on_command("FORCE_TIER", {"tier": "L1", "ttl_s": 0})
    assert r["ok"]
    assert env.fsm.state == "SWITCHING"  # 管理员覆盖


# ---- 恢复评估旁路（row22/23 的配套行为） ----

def test_recovery_eval_bypasses_cooldown_once():
    env = _Env(solve=lambda s: _sol(pose="client"))
    env.fsm._enter("FAILBACK", "EV_SVR_DEAD")
    env.fsm.on_hello_ack({"epoch": 0x8000_0005})
    env.fsm.recovery_eval = True
    env.fsm.pending_eval = "EV_PERIODIC"
    env.fsm._enter("EVALUATING", "EV_PERIODIC")
    env.fsm.step()  # diff=pose；冷却 30s 中但 recovery_eval → 放行
    assert env.fsm.state == "SWITCHING"
    assert not env.fsm.recovery_eval  # 一次性
    # 下一次评估不再旁路
    env.fsm.on_ack({"epoch": env.fsm.epoch, "ok": True, "applied_ms": 50.0})
    env2_diff = diff_placement(env.fsm.placement,
                               env.fsm._materialize(_sol(pose="server"), _snap(), "EV_PERIODIC"))
    assert env2_diff  # 解回到 server 会产生 diff
    env.fsm.pending_eval = "EV_PERIODIC"
    env.fsm._enter("EVALUATING", "EV_PERIODIC")
    env.fsm.solve = lambda s: _sol(pose="server")
    env.fsm.step()
    assert env.fsm.state == "STABLE"  # 变更支路仍在长冷却 → 评估被压制


def test_force_tier_ttl_expiry_triggers_evaluating():
    env = _Env()
    env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 5.0})  # 带 ttl 的强制档
    assert env.fsm.state == "SWITCHING"
    assert env.fsm.forced_until_ms == 5000.0
    env.fsm.on_ack({"epoch": 1, "ok": True, "applied_ms": 80.0})
    env.clock.ms = 5001.0
    env.fsm.step()
    assert env.fsm.state == "EVALUATING"  # ttl 到期 → 自动重评估


def test_no_capacity_holds_config_placement():
    """容量未测得（bw=None）：自动评估不动作保持配置初值（回归：passive 兜底曾按 0.05 切全本地）。"""
    env = _Env(solve=lambda s: _sol(pose="client"))
    env.hub._snap.bw_ewma_mbps = None
    calls = {"n": 0}

    def counting(s):
        calls["n"] += 1
        return _sol(pose="client")

    env.fsm.solve = counting
    env.rules.events.append("EV_BW_DOWN")
    env.clock.ms += 6000  # 周期到期
    env.fsm.step()  # 事件上升沿 → EVALUATING
    env.fsm.step()  # 评估：无容量 → 回 STABLE，零解算零 patch
    assert calls["n"] == 0 and len(env.patches) == 0
    assert env.fsm.state == "STABLE"
    env.hub._snap.bw_ewma_mbps = 10.0  # 容量测得 → 恢复自动决策
    env.rules.events.append("EV_BW_DOWN")
    env.fsm.step()
    env.fsm.step()
    assert calls["n"] == 1 and len(env.patches) == 1


def test_force_ttl_pins_against_auto_evaluation():
    """FORCE ttl 窗内档位钉住：事件/周期评估挂起不抢档（实验矩阵需固定档跑批）；窗过恢复。"""
    env = _Env(solve=lambda s: _sol(pose="client"))
    env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 300.0})
    assert len(env.patches) == 1 and env.fsm.state == "SWITCHING"
    env.fsm.on_ack({"epoch": 1, "ok": True, "applied_ms": 80.0})  # 采纳 → COOLDOWN
    calls = {"n": 0}

    def counting(s):
        calls["n"] += 1
        return _sol(pose="server")  # 与现档不同 → 一旦评估必然产生 diff

    env.fsm.solve = counting
    for t in range(1, 6):  # 5 个周期（远小于 ttl）：事件+周期都不触发评估
        env.clock.ms = t * 6000.0
        env.rules.events.append("EV_BW_DOWN")
        env.fsm.step()
        env.fsm.step()
    assert calls["n"] == 0 and len(env.patches) == 1  # 钉住：零解算、零新 patch
    env.rules.clear_pending()  # 清掉钉住期堆积的边缘事件
    env.clock.ms = 301000.0  # ttl 过期
    env.fsm.step()  # 到期 → 挂起一次周期评估
    env.fsm.step()  # 周期兜底 = 约束核查：现役档（FORCED L2）合法 → 保持不漂移
    assert calls["n"] == 0 and len(env.patches) == 1  # 不向内核最优漂移
    assert env.fsm.state == "STABLE"
    env.rules.events.append("EV_BW_DOWN")  # 事件触发才全量重解
    env.fsm.step()
    env.fsm.step()
    assert calls["n"] == 1 and len(env.patches) == 2  # 事件驱动恢复


def test_periodic_constraint_check_holds_legal_placement():
    """周期兜底 = 约束核查：现役档合法则不向内核最优漂移（配置/用户指定优先）。"""
    env = _Env(solve=lambda s: _sol(pose="client"))  # 内核偏好 client，与现役 L0（pose server）不同
    calls = {"n": 0}

    def counting(s):
        calls["n"] += 1
        return _sol(pose="client")

    env.fsm.solve = counting
    env.clock.ms = 6000.0  # 周期到期
    env.fsm.step()  # → EVALUATING（周期兜底）
    env.fsm.step()  # 约束核查：现役档合法 → 保持
    assert calls["n"] == 0 and len(env.patches) == 0
    assert env.fsm.state == "STABLE"
    env.rules.events.append("EV_BW_DOWN")  # 事件触发才全量重解
    env.fsm.step()
    env.fsm.step()
    assert calls["n"] == 1 and len(env.patches) == 1


def test_manual_set_placement_command():
    env = _Env()
    r = env.fsm.on_command("SET_PLACEMENT", {"patch": {
        "pose": {"side": "client", "tier": "c1", "params": {"fps": 30}}}})
    assert r["ok"] and r["epoch"] == 1
    assert env.fsm.state == "SWITCHING"
    assert env.patches[0].reason == Reason.EV_MANUAL


def test_nack_aborts_patch_to_evaluating():
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()
    env.fsm.on_ack({"epoch": 1, "ok": False, "error": "violates_C1"})
    assert env.fsm.state == "EVALUATING"
    assert env.fsm.patch is None


def test_valve_applied_syncs_epoch_high_band():
    env = _Env()
    valve_cfg = PlacementConfig(epoch=0x8000_0001, tier="L3",
                                assignments={
                                    "pose": Assignment(side="client", tier="c0",
                                                       params={"fps": 30, "preset": "640x480"}),
                                    "asr": Assignment(side="client", tier="zipformer-zh-14M-int8"),
                                    "score": Assignment(side="client", tier="laya-322M")},
                                reason=Reason.EV_FAILBACK, origin_ts_ms=0.0)
    env.fsm.on_valve_applied(valve_cfg)
    assert env.fsm.epoch == 0x8000_0001
    assert env.fsm.placement.tier == "L3"
    # 后续常规 patch 从高段继续 +1
    env.rules.events.append("EV_BW_UP")
    env.hub.set_alive()
    env.fsm.step()
    env.fsm.step()
    assert len(env.patches) == 1
    assert env.fsm.epoch == 0x8000_0002


def test_describe_shape():
    env = _Env()
    d = env.fsm.describe()
    assert set(d) >= {"state", "tier", "epoch", "assignments", "thresholds"}
    assert len(d["thresholds"]) >= 20


def test_nack_backoff_defers_reevaluation():
    """NACK 退避窗：窗内不重评估；窗过周期核查——现役合法不重发被拒改写（无违规不动）。"""
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()
    assert env.fsm.state == "SWITCHING" and env.fsm.epoch == 1 and len(env.patches) == 1
    env.fsm.on_ack({"epoch": 1, "ok": False, "error": "violates_ARBIT"})
    assert env.fsm.state == "EVALUATING" and env.fsm.patch is None
    calls = {"n": 0}

    def counting_solve(s):
        calls["n"] += 1
        return _sol(pose="client")

    env.fsm.solve = counting_solve
    env.clock.ms += 500  # 退避窗（默认 2000ms）内
    env.fsm.step()
    env.fsm.step()
    assert calls["n"] == 0  # 窗内不做解算
    assert len(env.patches) == 1 and env.fsm.epoch == 1  # 不重发、epoch 不涨
    assert env.fsm.state == "EVALUATING"
    env.clock.ms += 2000  # 越过退避窗
    env.fsm.step()  # 周期约束核查：现役档合法 → 不重发被拒改写
    assert calls["n"] == 0  # 零解算
    assert len(env.patches) == 1 and env.fsm.epoch == 1  # epoch 不涨
    assert env.fsm.state == "STABLE"


def test_ack_ok_clears_nack_backoff():
    """NACK 武装退避门；窗过事件驱动重解，成功采纳即清门，后续评估不被旧窗拖延。"""
    env = _Env(solve=lambda s: _sol(pose="client"))
    _to_evaluating(env)
    env.fsm.step()
    env.fsm.on_ack({"epoch": 1, "ok": False, "error": "violates_ARBIT"})
    assert env.fsm.nack_backoff_until_ms is not None  # NACK 武装退避门
    env.clock.ms += 500
    env.fsm.step()
    assert len(env.patches) == 1  # 窗内不重发
    env.clock.ms += 3000  # 窗过
    env.fsm.step()  # 周期约束核查：现役合法 → 保持不重发
    assert len(env.patches) == 1 and env.fsm.state == "STABLE"
    env.rules.events.append("EV_BW_DOWN")  # 事件触发全量重解
    env.fsm.step()  # → EVALUATING
    env.clock.ms += 100
    env.fsm.step()  # patch2（pose server→client 有 diff）
    assert len(env.patches) == 2 and env.fsm.epoch == 2
    env.fsm.on_ack({"epoch": 2, "ok": True})
    assert env.fsm.nack_backoff_until_ms is None  # 成功采纳即清门
    env.rules.events.append("EV_BW_DOWN")
    env.fsm.step()  # COOLDOWN + 上升沿 → EVALUATING
    env.clock.ms += 100
    env.fsm.step()  # 同解无 diff → STABLE，不被门拖住
    assert env.fsm.state == "STABLE"


# ---- R5：FORCE 保持语义（ttl_s≤0=保持到下一条命令）与解除 ----

def test_force_sticky_blocks_event_and_periodic():
    env = _Env(solve=lambda s: _sol(pose="client"))
    env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 0})  # 保持语义
    env.fsm.on_ack({"epoch": 1, "ok": True, "applied_ms": 60.0})
    assert env.fsm.state == "COOLDOWN" and env.fsm._forced
    env.rules.events.append("EV_BW_DOWN")  # 事件上升沿
    env.clock.ms += 6000                   # 周期也到期
    env.fsm.step()
    env.fsm.step()
    assert env.fsm.state == "COOLDOWN"     # 钉住：事件/周期都被挂起
    assert len(env.patches) == 1           # 自动决策零 patch（仅 FORCE 那一条）


def test_force_sticky_has_no_expiry():
    env = _Env()
    env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 0})
    env.fsm.on_ack({"epoch": 1, "ok": True, "applied_ms": 60.0})
    env.clock.ms += 600_000                # 10 分钟：无 ttl → 永不到期
    env.fsm.step()
    assert env.fsm._forced and env.fsm.forced_until_ms is None


def test_force_release_resumes_auto():
    env = _Env()  # 默认解=全 server，与被钉住的 L2（pose 本地）产生真实 diff
    env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 0})
    env.fsm.on_ack({"epoch": 1, "ok": True, "applied_ms": 60.0})
    env.fsm.cooldowns.clear()              # 清冷却，专测解除
    r = env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 0, "release": True})
    assert r["ok"] and r["detail"]["released"]
    assert not env.fsm._forced and env.fsm.state == "EVALUATING"
    env.fsm.step()
    assert env.fsm.state == "SWITCHING"    # 自动决策恢复（解回 server 产生 diff）
    assert env.patches[-1].reason == Reason.EV_PERIODIC


def test_describe_exposes_force_state():
    env = _Env()
    env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 0})
    d = env.fsm.describe()
    assert d["force"]["active"] and d["force"]["tier"] == "L2" and d["force"]["until_ms"] is None


def test_failback_clears_force():
    env = _Env()
    env.fsm.on_command("FORCE_TIER", {"tier": "L2", "ttl_s": 0})
    env.hub.dead = True
    env.fsm.step()
    assert env.fsm.state == "FAILBACK"
    assert not env.fsm._forced             # 安全优先于手动固定
