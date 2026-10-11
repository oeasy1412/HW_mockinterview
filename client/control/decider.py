"""DecisionFSM — 决策器状态机（T8；D1 裁决：宿主=client 进程）。

§4.2 完整转移表 24 行的唯一实现；_enter 是唯一状态写入口（每跳发 decider.state 遥测）。
决策主循环（§4.3）：100ms tick → 心跳观测 → 规则边沿 → 状态处置 → 冷却到期。
FORCE/手动（转移 #3/#8/#15/#20/#24）旁路迟滞与冷却；min-cut 内核经 SolverFn 注入。
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Protocol

from pydantic import BaseModel

from common.costmodel.solver import MinCutSolution, MonitorSnapshot
from common.schema.placement import (
    Assignment, Branch, PlacementConfig, Reason, check_epoch_monotonic, merge_epoch,
)
from common.telemetry import wire_kind
from common.util.clock import MonoClock
from .events import EventRules, SignalSample, Thresholds
from .rule_shell import apply as shell_apply
from .rule_shell import ASR_CLIENT_TIER, ASR_SERVER_TIER, tier_assignments, tier_by_band

STATES = ("STABLE", "EVALUATING", "SWITCHING", "COOLDOWN", "FAILBACK")


class SignalView(Protocol):
    """FSM 对信号源的最小冻结接口（B2-07；实现者 = SignalHub，测试合成 _Hub duck 兼容）。

    成员 = DecisionFSM 实际消费面（step + _sample）；新增信号先扩此协议再进 FSM。
    """

    @property
    def heartbeat_dead(self) -> bool: ...

    @property
    def heartbeat_alive(self) -> bool: ...

    def rtt_ewma(self) -> float | None: ...

    def bw_effective(self) -> float | None: ...

    def fps(self) -> float | None: ...

    def rtf(self) -> tuple[float | None, float | None]: ...

    def laya(self) -> tuple[float | None, int, int]: ...

    def backlog(self) -> tuple[int, int] | None: ...

    def server_pose_ms(self) -> float | None: ...

    def server_score_ms(self) -> float | None: ...

    def server_backlog_bytes(self) -> int | None: ...

    def snapshot(self) -> MonitorSnapshot: ...

    def maybe_emit_rtt(self, now_ms: float) -> None: ...


class DecisionConfig(BaseModel):
    """toml [control] 直映射（B2-04 更名：server.toml [controlplane] 死表已删）。"""

    tick_ms: int = 100
    eval_period_s: float = 5.0
    ack_timeout_ms: float = 2000.0
    cooldown_s: float = 10.0
    failback_cooldown_s: float = 30.0
    heartbeat_timeout_s: float = 3.0
    thresholds: Thresholds = Thresholds()


def diff_placement(cur: PlacementConfig, cand: PlacementConfig) -> dict[Branch, Assignment]:
    return {b: a for b, a in cand.assignments.items() if a != cur.assignments.get(b)}


class DecisionFSM:
    def __init__(self, signals: SignalView, rules: EventRules,
                 solve: Callable[[MonitorSnapshot], MinCutSolution],
                 emit_patch: Callable[[PlacementConfig], Any],
                 cfg: DecisionConfig, *,
                 emit_event: Callable[[str, dict], None] | None = None,
                 clock: MonoClock | None = None) -> None:
        self.signals = signals
        self.rules = rules
        self.solve = solve
        self.emit_patch_fn = emit_patch
        self.cfg = cfg
        self.emit_event = emit_event or (lambda kind, v: None)
        self.clock = clock or MonoClock()
        self.state = "STABLE"
        self.epoch = 0
        self.placement = self._mk_placement(tier_assignments("L0"), Reason.EV_PERIODIC, 0, "L0")
        self.reason: str | None = None
        self.cooldowns: dict[Branch, float] = {}
        self.pending_eval: str | None = None
        self.periodic_last_ms = 0.0
        self.forced_until_ms: float | None = None
        self.patch: dict | None = None  # {epoch, cfg, branches, retry, sent_ms}
        self.recovery_eval = False
        self.last_applied_ms: float | None = None
        self.suppressed_by: str | None = None
        self.state_history: list[tuple[str, str | None]] = [(self.state, None)]

    # ---- 工具 ----

    def _mk_placement(self, asg: dict, reason: Reason, epoch: int,
                      tier: str | None = None) -> PlacementConfig:
        return PlacementConfig(epoch=epoch, tier=tier, assignments=asg,
                               reason=reason, origin_ts_ms=self.clock.now_ms())

    def _now_ms(self) -> float:
        return self.clock.now_ms()

    def _enter(self, state: str, reason: str | None = None) -> None:
        """唯一状态写入口 + decider.state 遥测。"""
        prev = self.state
        self.state = state
        if reason is not None:
            self.reason = reason
        self.state_history.append((state, reason))
        self.emit_event("decider.state", {"from": prev, "to": state, "reason": self.reason})

    def _sample(self) -> SignalSample:
        laya_ms, over, under = self.signals.laya()
        rtf_ewma, rtf_p95 = self.signals.rtf()
        bl = self.signals.backlog()
        return SignalSample(
            now_s=self._now_ms() / 1000.0,
            rtt_ms=self.signals.rtt_ewma(),
            bw_mbps=self.signals.bw_effective(),
            backlog_frames=bl[0] if bl else None,
            backlog_bytes=bl[1] if bl else None,
            fps=self.signals.fps(),
            rtf_ewma=rtf_ewma, rtf_p95=rtf_p95,
            laya_ms=laya_ms, laya_over_streak=over, laya_under_streak=under,
            pose_svr_ms=self.signals.server_pose_ms(),
            laya_svr_ms=self.signals.server_score_ms(),
            svr_backlog_bytes=self.signals.server_backlog_bytes(),
        )

    def _periodic_due(self) -> bool:
        return self._now_ms() - self.periodic_last_ms >= self.cfg.eval_period_s * 1000.0

    def _cooldown_expired(self, branches: Iterable[Branch]) -> bool:
        now = self._now_ms()
        return all(now >= self.cooldowns.get(b, 0.0) for b in branches)

    # ---- 主循环（§4.3） ----

    async def run(self, *, stop: Any = None) -> None:
        import asyncio
        while True:
            if stop is not None and stop.is_set():
                return
            self.step()
            await asyncio.sleep(self.cfg.tick_ms / 1000.0)

    def step(self) -> None:
        now_ms = self._now_ms()
        self.signals.maybe_emit_rtt(now_ms)  # 接口由 SignalView Protocol 保证（B2-07）
        if self.forced_until_ms is not None and now_ms >= self.forced_until_ms:
            self.forced_until_ms = None
            self.pending_eval = self.pending_eval or "EV_PERIODIC"  # D5：ttl 到期触发评估
        self.rules.update(self._sample())
        dead = self.signals.heartbeat_dead
        if dead and self.state != "FAILBACK":
            self._enter("FAILBACK", "EV_SVR_DEAD")  # 转移 #4/#9/#14/#21
        elif self.state == "FAILBACK":
            if self.signals.heartbeat_alive:
                self.recovery_eval = True
                self._enter("EVALUATING", "EV_PERIODIC")  # 转移 #23
        elif self.state in ("STABLE", "COOLDOWN"):
            ev = self.rules.poll_rising_edges()
            if ev:
                self.pending_eval = ev  # 转移 #1/#18
                self._enter("EVALUATING", ev)
            elif self._periodic_due():
                self.periodic_last_ms = now_ms
                self.pending_eval = "EV_PERIODIC"
                self._enter("EVALUATING", "EV_PERIODIC")  # 转移 #2/#19
        elif self.state == "EVALUATING":
            self._evaluate()  # 转移 #5/#6/#7
        elif self.state == "SWITCHING":
            self._check_ack_deadline(now_ms)  # 转移 #11/#12/#13
        self._expire_cooldowns(now_ms)  # 转移 #16/#17

    # ---- 评估（§4.3 _evaluate，调用点①②③④） ----

    def _evaluate(self) -> None:
        reason = self.pending_eval or "EV_PERIODIC"
        snap = self.signals.snapshot()
        sol = self.solve(snap)
        cand = self._materialize(sol, snap, reason)
        cand = shell_apply(cand, snap, self.rules.restrictions())
        diff = diff_placement(self.placement, cand)
        if not diff:
            self._enter("STABLE", reason)  # 转移 #5（debug 级，无日志噪音）
            self.pending_eval = None
            return
        if not self.recovery_eval and not self._cooldown_expired(diff.keys()):
            self.suppressed_by = ",".join(
                b for b in diff if self._now_ms() < self.cooldowns.get(b, 0.0))
            self._enter("STABLE", reason)  # 转移 #7
            self.pending_eval = None
            return
        self.recovery_eval = False
        self._emit_patch(diff, reason)  # 转移 #6
        self.pending_eval = None

    @classmethod
    def _reason_of(cls, reason: str) -> Reason:
        """事件 id → Reason 枚举。B2-04：表外 id（EV_BACKLOG/EV_RTT_DOWN/EV_DEV_RECOVER）
        已收编进 Reason；":branch" 后缀取基名（branch 维度走遥测，不进 patch.reason）。"""
        base = reason.split(":", 1)[0]
        try:
            return Reason(base)
        except ValueError:
            return Reason.EV_PERIODIC  # 不可达兜底：PRIORITY 基名 ⊆ 枚举由 test_config_truth 钉死

    def _materialize(self, sol: MinCutSolution, snap: MonitorSnapshot,
                     reason: str) -> PlacementConfig:
        """调用点③：side←sol；pose tier 按 BW 频带；asr/score tier 由 side 经 C1/C2/C5。"""
        band = tier_by_band(snap.bw_ewma_mbps, self.cfg.thresholds)
        pose_tier = {"L0": "c2", "L1": "c1", "L2": "c1", "L3": "c0"}[band]
        pose_side = sol.branches["pose"].side
        params: dict = {"fps": 15 if pose_side == "server" else 30}
        if pose_side == "client" and pose_tier == "c0":
            params["preset"] = "640x480"
        asg = {
            "pose": Assignment(side=pose_side, tier=pose_tier, params=params),
            "asr": Assignment(side=sol.branches["asr"].side,
                              tier=ASR_CLIENT_TIER if sol.branches["asr"].side == "client"
                              else ASR_SERVER_TIER),
            "score": Assignment(side=sol.branches["score"].side,
                                tier="rubric" if sol.branches["score"].side == "client"
                                else "laya-322M"),
        }
        return self._mk_placement(asg, self._reason_of(reason), self.epoch, band)

    def _emit_patch(self, diff: dict[Branch, Assignment], reason: str) -> None:
        """转移 #6/#3/#8/#15/#20/#24 共用：epoch+1、广播、启动 ack 死线。"""
        new_epoch = self.epoch + 1
        cfg = self._mk_placement(
            {**self.placement.assignments, **diff}, Reason(reason), new_epoch,
            self._tier_of(diff))
        self.epoch = new_epoch
        self.patch = {"epoch": new_epoch, "cfg": cfg, "branches": sorted(diff.keys()),
                      "retry": 0, "sent_ms": self._now_ms()}
        self.emit_patch_fn(cfg)
        self.emit_event("decider.event", {"event": "PATCH", "epoch": new_epoch,
                                          "patch": {b: a.model_dump() for b, a in diff.items()},
                                          "reason": reason})
        self._enter("SWITCHING", reason)

    def _tier_of(self, diff: dict[Branch, Assignment]) -> str | None:
        by_pose = diff.get("pose") or self.placement.assignments["pose"]
        if by_pose.side == "client" and by_pose.tier == "c0":
            return "L3"
        if by_pose.side == "client":
            return "L2"
        return "L0" if by_pose.tier == "c2" else "L1"

    # ---- SWITCHING 处置 ----

    def _check_ack_deadline(self, now_ms: float) -> None:
        if self.patch is None or now_ms < self.patch["sent_ms"] + self.cfg.ack_timeout_ms:
            return  # 转移 #11（继续等待）
        if self.patch["retry"] == 0:
            self.patch["retry"] = 1
            self.patch["sent_ms"] = now_ms
            self.emit_patch_fn(self.patch["cfg"])  # 转移 #12：原样重发（epoch 不变）
            self.emit_event("decider.event", {"event": "exec.ack.timeout",
                                              "epoch": self.patch["epoch"]})
        else:
            self.emit_event("decider.event", {"event": "exec.fail",
                                              "epoch": self.patch["epoch"]})
            self.patch = None
            self._enter("FAILBACK", "EV_SVR_DEAD")  # 转移 #13（执行器看门狗接管）

    def on_ack(self, ack: dict) -> None:
        """转移 #10；部分 ACK 逐支路记录（executor 单 ACK 覆盖全部 diff 支路）。"""
        if self.patch is None or ack.get("epoch") != self.patch["epoch"]:
            return  # 旧 ACK 忽略
        ok = bool(ack.get("ok", False))
        if not ok:
            self.emit_event("decider.event", {"event": "NACK",
                                              "epoch": ack.get("epoch"),
                                              "err": ack.get("error") or ack.get("payload", {}).get("err")})
            self.patch = None
            self.pending_eval = "EV_PERIODIC"
            self._enter("EVALUATING", "EV_PERIODIC")  # nack → 重评估（表外补充，见报告）
            return
        self.last_applied_ms = ack.get("applied_ms")
        self.placement = self.patch["cfg"]
        now = self._now_ms()
        for b in self.patch["branches"]:
            self.cooldowns[b] = now + self.cfg.cooldown_s * 1000.0
        self.emit_event("placement.changed", {
            "ok": True, "epoch": self.patch["epoch"],
            "applied_ms": self.last_applied_ms, "reason": self.reason,
            "detail": ack.get("detail", {})})
        self.patch = None
        self._enter("COOLDOWN", self.reason)  # 转移 #10

    def on_hello_ack(self, msg: dict) -> None:
        """转移 #22：merge_epoch 采纳 + 30s 长冷却 + 一次性恢复评估位。"""
        merged = merge_epoch(self.epoch, int(msg.get("epoch", 0)))
        self.epoch = merged
        now = self._now_ms()
        for b in ("pose", "asr", "score"):
            self.cooldowns[b] = now + self.cfg.failback_cooldown_s * 1000.0
        self.recovery_eval = True
        self.emit_event("decider.event", {"event": "hello.merge", "epoch": merged})
        if self.state == "FAILBACK":
            self._enter("COOLDOWN", "EV_FAILBACK")

    def on_valve_applied(self, cfg: PlacementConfig) -> None:
        """安全阀自切 L3 后同步（epoch 进高段、placement=L3；状态保持 FAILBACK）。"""
        self.epoch = max(self.epoch, cfg.epoch)
        self.placement = cfg

    # ---- 命令（转移 #3/#8/#15/#20/#24；旁路迟滞与冷却） ----

    def on_command(self, cmd: str, payload: dict) -> dict:
        if cmd == "FORCE_TIER":
            tier = payload["tier"]
            ttl_s = float(payload.get("ttl_s", 0.0))
            self.forced_until_ms = (self._now_ms() + ttl_s * 1000.0) if ttl_s > 0 else None
            asg = tier_assignments(tier)
            diff = diff_placement(self.placement,
                                  self._mk_placement(asg, Reason.EV_FORCE, self.epoch, tier))
            if not diff:
                self.emit_event("decider.event", {"event": "FORCE_TIER.noop", "tier": tier})
                return {"ok": True, "detail": {"noop": tier}}
            self._emit_patch(diff, "EV_FORCE")
            return {"ok": True, "epoch": self.epoch}
        if cmd == "SET_PLACEMENT":
            patch = payload.get("patch") or {}
            diff = {b: Assignment.model_validate(a) if isinstance(a, dict) else a
                    for b, a in patch.items()}
            if not diff:
                return {"ok": False, "err": "empty_patch"}
            self._emit_patch(diff, "EV_MANUAL")
            return {"ok": True, "epoch": self.epoch}
        return {"ok": False, "err": "unknown_cmd"}

    # ---- 冷却到期（转移 #16/#17） ----

    def _expire_cooldowns(self, now_ms: float) -> None:
        expired = [b for b, dl in self.cooldowns.items() if now_ms >= dl]
        for b in expired:
            del self.cooldowns[b]
        if self.state == "COOLDOWN":
            if not self.cooldowns:
                self._enter("STABLE", self.reason)  # 转移 #16
            # else 转移 #17：维持

    # ---- 状态出口（ControlLink state 推送素材） ----

    def describe(self) -> dict:
        return {
            "state": self.state,
            "tier": self.placement.tier,
            "epoch": self.epoch,
            "reason": self.reason,
            "assignments": {b: a.model_dump() for b, a in self.placement.assignments.items()},
            "thresholds": self.cfg.thresholds.model_dump(),
            "last_applied_ms": self.last_applied_ms,
        }
