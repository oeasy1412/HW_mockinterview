"""DecisionFSM — 决策器状态机（宿主=client 进程；_enter 唯一状态写入口，24 行转移表唯一实现）。
周期兜底=约束核查、事件/恢复才全量重解；FORCE ttl 钉住旁路一切；min-cut 经 solve 注入（策略模式缝）。"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Protocol

from pydantic import BaseModel

from common.costmodel.solver import MinCutSolution, MonitorSnapshot
from common.schema.placement import (
    Assignment, Branch, PlacementConfig, Reason, SCORE_SERVER_TIER, merge_epoch,
)
from common.telemetry import wire_kind
from common.util.clock import MonoClock
from .events import EventRules, SignalSample, Thresholds
from .rule_shell import apply as shell_apply
from .rule_shell import ASR_CLIENT_TIERS, ASR_CLIENT_TIER, ASR_SERVER_TIER, tier_assignments, tier_by_band, validate_only

# 五态：稳定/评估/切换/冷却四态状态机 + FAILBACK（安全阀直切兜底后的决策面镜像态）
STATES = ("STABLE", "EVALUATING", "SWITCHING", "COOLDOWN", "FAILBACK")


class SignalView(Protocol):
    """FSM 对信号源的最小冻结接口（实现者 = SignalHub）；新增信号先扩此协议再进 FSM。"""

    @property
    def heartbeat_dead(self) -> bool: ...

    @property
    def heartbeat_alive(self) -> bool: ...

    def rtt_ewma(self) -> float | None: ...

    def bw_effective(self) -> float | None: ...

    def fps(self) -> float | None: ...

    def rtf(self) -> tuple[float | None, float | None]: ...

    def asr_active_side(self) -> str | None: ...

    def laya(self) -> tuple[float | None, int, int]: ...

    def backlog(self) -> tuple[int, int] | None: ...

    def server_pose_ms(self) -> float | None: ...

    def server_score_ms(self) -> float | None: ...

    def server_backlog_bytes(self) -> int | None: ...

    def host_cpu(self) -> float | None: ...

    def host_mem(self) -> float | None: ...

    def host_bat(self) -> float | None: ...

    def snapshot(self) -> MonitorSnapshot: ...

    def maybe_emit_rtt(self, now_ms: float) -> None: ...


class DecisionConfig(BaseModel):
    """toml [control] 段直映射（client toml 配置）。"""

    tick_ms: int = 100
    eval_period_s: float = 5.0
    ack_timeout_ms: float = 2000.0
    cooldown_s: float = 30.0
    failback_cooldown_s: float = 30.0
    nack_backoff_ms: float = 2000.0  # NACK 退避窗：同 diff 被拒后的最小重评估间隔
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
        self.nack_backoff_until_ms: float | None = None  # NACK 退避门（成功采纳/判死/重连时清）
        self.periodic_last_ms = 0.0
        self.snapshot_last_ms = 0.0  # 决策快照遥测上拍时间（STABLE 态独立计时，与周期评估同周期）
        self.forced_until_ms: float | None = None
        self._forced = False  # R5：FORCE 钉住态（ttl_s≤0=保持到下一条命令）
        self._forced_tier: str | None = None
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
            asr_side=self.signals.asr_active_side(),
            laya_ms=laya_ms, laya_over_streak=over, laya_under_streak=under,
            pose_svr_ms=self.signals.server_pose_ms(),
            laya_svr_ms=self.signals.server_score_ms(),
            svr_backlog_bytes=self.signals.server_backlog_bytes(),
            cpu_pct=self.signals.host_cpu(),
            mem_pct=self.signals.host_mem(),
            bat_pct=self.signals.host_bat(),
        )

    def _periodic_due(self) -> bool:
        return self._now_ms() - self.periodic_last_ms >= self.cfg.eval_period_s * 1000.0

    def _cooldown_expired(self, branches: Iterable[Branch]) -> bool:
        now = self._now_ms()
        return all(now >= self.cooldowns.get(b, 0.0) for b in branches)

    # ---- 主循环 ----

    def _maybe_emit_snapshot(self, now_ms: float) -> None:
        """决策快照遥测：STABLE 态每 5s 一条（tier+reason+输入信号），只展示不改决策。"""
        if now_ms - self.snapshot_last_ms < self.cfg.eval_period_s * 1000.0:
            return
        self.snapshot_last_ms = now_ms
        bl = self.signals.backlog()
        self.emit_event("decision.snapshot", {
            "tier": self.placement.tier,
            "reason": self.reason,
            "fps": self.signals.fps(),
            "bw_mbps": self.signals.bw_effective(),
            "rtt_ms": self.signals.rtt_ewma(),
            "backlog_bytes": bl[1] if bl else None,
        })

    async def run(self, *, stop: Any = None) -> None:
        import asyncio
        while True:
            if stop is not None and stop.is_set():
                return
            self.step()
            await asyncio.sleep(self.cfg.tick_ms / 1000.0)

    def step(self) -> None:
        now_ms = self._now_ms()
        self.signals.maybe_emit_rtt(now_ms)  # 接口由 SignalView Protocol 保证
        if self._forced and self.forced_until_ms is not None and now_ms >= self.forced_until_ms:
            self._forced = False
            self._forced_tier = None
            self.forced_until_ms = None
            self.pending_eval = self.pending_eval or "EV_PERIODIC"  # FORCE ttl 到期 → 挂起一次周期评估
        self.rules.update(self._sample())
        dead = self.signals.heartbeat_dead
        if dead and self.state != "FAILBACK":
            self._forced = False  # 安全优先：判死兜底覆盖手动固定（R5）
            self._forced_tier = None
            self.nack_backoff_until_ms = None  # 判死清退避门，免拖住重连恢复评估
            self._enter("FAILBACK", "EV_SVR_DEAD")  # 任一态心跳判死 → 进 FAILBACK
        elif self.state == "FAILBACK":
            if self.signals.heartbeat_alive:
                self.recovery_eval = True
                self._enter("EVALUATING", "EV_PERIODIC")  # FAILBACK 中重连成功 → 一次性恢复评估
        elif self.state in ("STABLE", "COOLDOWN"):
            if self._forced and (self.forced_until_ms is None or now_ms < self.forced_until_ms):
                pass  # FORCE 钉住：ttl 窗内，或保持态（ttl_s≤0=保持到下一条命令，R5）
            else:
                ev = self.rules.poll_rising_edges()
                if ev:
                    self.pending_eval = ev  # 规则上升沿事件入队 → 进 EVALUATING
                    self._enter("EVALUATING", ev)
                elif self._periodic_due():
                    self.periodic_last_ms = now_ms
                    self.pending_eval = "EV_PERIODIC"
                    self._enter("EVALUATING", "EV_PERIODIC")  # 周期评估到期 → 进 EVALUATING
        elif self.state == "EVALUATING":
            if (self.nack_backoff_until_ms is not None and now_ms < self.nack_backoff_until_ms) \
                    or self._forced \
                    or (self.forced_until_ms is not None and now_ms < self.forced_until_ms):
                pass  # NACK 退避窗 / FORCE 钉住窗（含保持态）：停留不重评估
            else:
                self._evaluate()  # 评估：无差异回 STABLE / 被冷却压制 / 发 patch 进 SWITCHING
        elif self.state == "SWITCHING":
            self._check_ack_deadline(now_ms)  # ack 死线：继续等待 / 原样重发 / 判死进 FAILBACK
        self._expire_cooldowns(now_ms)  # 冷却到期：全部到期回 STABLE，否则维持
        if self.state == "STABLE":
            self._maybe_emit_snapshot(now_ms)  # 决策快照遥测（展示面，不改决策）

    # ---- 评估（_evaluate：解算 → 材化 → 外壳修正 → 差异下发） ----

    def _evaluate(self) -> None:
        reason = self.pending_eval or "EV_PERIODIC"
        snap = self.signals.snapshot()
        if snap.bw_ewma_mbps is None:
            self._enter("STABLE", reason)  # 容量未测得：无测量不决策，保持配置初值
            self.pending_eval = None
            return
        # 周期兜底 = 约束核查：现役档违反测得约束才纠正；事件触发/恢复评估才全量重解
        # （内核最优 ≠ 必须迁移：用户/初值指定的模型归属优先，卡了也是指定模型）
        if reason == "EV_PERIODIC" and not self.recovery_eval \
                and validate_only(self.placement, snap, self.rules.restrictions()) is None:
            self._enter("STABLE", reason)  # 现役档合法 → 保持，不向内核最优漂移
            self.pending_eval = None
            return
        sol = self.solve(snap)
        cand = self._materialize(sol, snap, reason)
        cand = shell_apply(cand, snap, self.rules.restrictions())
        diff = diff_placement(self.placement, cand)
        if not diff:
            self._enter("STABLE", reason)  # 评估无差异 → 回 STABLE（debug 级，无日志噪音）
            self.pending_eval = None
            return
        if not self.recovery_eval and not self._cooldown_expired(diff.keys()):
            self.suppressed_by = ",".join(
                b for b in diff if self._now_ms() < self.cooldowns.get(b, 0.0))
            self._enter("STABLE", reason)  # 变更支路仍在冷却 → 压制本次，回 STABLE
            self.pending_eval = None
            return
        self.recovery_eval = False
        self._emit_patch(diff, reason)  # 有差异且不在冷却 → epoch+1 发 patch 进 SWITCHING
        self.pending_eval = None

    @classmethod
    def _reason_of(cls, reason: str) -> Reason:
        """事件 id → Reason 枚举。表外 id（EV_BACKLOG/EV_RTT_DOWN/EV_DEV_RECOVER）
        已收编进 Reason；":branch" 后缀取基名（branch 维度走遥测，不进 patch.reason）。"""
        base = reason.split(":", 1)[0]
        try:
            return Reason(base)
        except ValueError:
            return Reason.EV_PERIODIC  # 不可达兜底：PRIORITY 基名 ⊆ 枚举由 test_config_truth 钉死

    def _client_asr_tier(self) -> str:
        """client 端 asr 档：现役档 ∈ ASR_CLIENT_TIERS 则漂移保留，否则标准 ASR_CLIENT_TIER。"""
        cur = self.placement.assignments["asr"]
        if cur.side == "client" and cur.tier in ASR_CLIENT_TIERS:
            return cur.tier
        return ASR_CLIENT_TIER

    def _materialize(self, sol: MinCutSolution, snap: MonitorSnapshot,
                     reason: str) -> PlacementConfig:
        """side←sol 解算；pose tier 按 BW 频带；asr/score tier 由 side 经 C1/C2/C5。
        client 端 asr 档漂移保留（_client_asr_tier）：部署配置指定的合法附加档不被周期材化回写。"""
        band = tier_by_band(snap.bw_ewma_mbps, self.cfg.thresholds)
        pose_tier = {"L0": "c2", "L1": "c1", "L2": "c1", "L3": "c0"}[band]
        pose_side = sol.branches["pose"].side
        params: dict = {"fps": 15 if pose_side == "server" else 30}
        if pose_side == "client" and pose_tier == "c0":
            params["preset"] = "640x480"
        asg = {
            "pose": Assignment(side=pose_side, tier=pose_tier, params=params),
            "asr": Assignment(side=sol.branches["asr"].side,
                              tier=ASR_SERVER_TIER if sol.branches["asr"].side == "server"
                              else self._client_asr_tier()),
            "score": Assignment(side=sol.branches["score"].side,
                                tier=SCORE_SERVER_TIER),  # 四档评分恒 laya，档位只变执行位置
        }
        return self._mk_placement(asg, self._reason_of(reason), self.epoch, band)

    def _emit_patch(self, diff: dict[Branch, Assignment], reason: str) -> None:
        """周期评估与 FORCE/手动下发共用的出口：epoch+1、广播、启动 ack 死线。"""
        new_epoch = self.epoch + 1
        # 带分支后缀的事件（EV_DEV_RECOVER:pose 等）须剥后缀取基名——直接 Reason()
        # 枚举化会 ValueError 炸掉 FSM 线程（决策永久卡死在 EVALUATING）
        cfg = self._mk_placement(
            {**self.placement.assignments, **diff}, self._reason_of(reason), new_epoch,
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
            return  # ack 死线未到：继续等待
        if self.patch["retry"] == 0:
            self.patch["retry"] = 1
            self.patch["sent_ms"] = now_ms
            self.emit_patch_fn(self.patch["cfg"])  # 死线到且未重发过：原样重发（epoch 不变）
            self.emit_event("decider.event", {"event": "exec.ack.timeout",
                                              "epoch": self.patch["epoch"]})
        else:
            self.emit_event("decider.event", {"event": "exec.fail",
                                              "epoch": self.patch["epoch"]})
            self.patch = None
            self.nack_backoff_until_ms = None  # 判死清退避门
            self._enter("FAILBACK", "EV_SVR_DEAD")  # 重发仍无 ack → 判执行器失联（看门狗接管）

    def on_ack(self, ack: dict) -> None:
        """ack 采纳 → 进 COOLDOWN；部分 ACK 逐支路记录（executor 单 ACK 覆盖全部 diff 支路）。"""
        if self.patch is None or ack.get("epoch") != self.patch["epoch"]:
            return  # 旧 ACK 忽略
        ok = bool(ack.get("ok", False))
        if not ok:
            self.emit_event("decider.event", {"event": "NACK",
                                              "epoch": ack.get("epoch"),
                                              "err": ack.get("error") or ack.get("payload", {}).get("err")})
            self.patch = None
            self.pending_eval = "EV_PERIODIC"
            self.nack_backoff_until_ms = self._now_ms() + self.cfg.nack_backoff_ms  # 退避：同 diff 勿每 tick 重发
            self._enter("EVALUATING", "EV_PERIODIC")  # nack → 重评估（表外补充，见报告）
            return
        self.last_applied_ms = ack.get("applied_ms")
        self.nack_backoff_until_ms = None  # 成功采纳即清退避门
        self.placement = self.patch["cfg"]
        now = self._now_ms()
        for b in self.patch["branches"]:
            self.cooldowns[b] = now + self.cfg.cooldown_s * 1000.0
        self.emit_event("placement.changed", {
            "ok": True, "epoch": self.patch["epoch"],
            "applied_ms": self.last_applied_ms, "reason": self.reason,
            "detail": ack.get("detail", {})})
        self.patch = None
        self._enter("COOLDOWN", self.reason)  # patch 采纳 → 各支路进冷却

    def on_hello_ack(self, msg: dict) -> None:
        """重连 hello：merge_epoch 采纳 + 30s 长冷却 + 一次性恢复评估位。"""
        merged = merge_epoch(self.epoch, int(msg.get("epoch", 0)))
        self.epoch = merged
        self.nack_backoff_until_ms = None  # 重连恢复评估不被旧退避窗拖住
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

    # ---- 命令（FORCE/手动下发；旁路迟滞与冷却） ----

    def on_command(self, cmd: str, payload: dict) -> dict:
        if cmd == "FORCE_TIER":
            if payload.get("release"):
                # R5：解除 FORCE（保持语义的出口）→ 清钉住 + recovery_eval 一次性旁路。
                # 必须旁路：周期核查是"现役档合法即保持"，解除要真回自动（内核最优）。
                self._forced = False
                self._forced_tier = None
                self.forced_until_ms = None
                self.pending_eval = self.pending_eval or "EV_PERIODIC"
                self.recovery_eval = True
                if self.state in ("STABLE", "COOLDOWN"):
                    self._enter("EVALUATING", "EV_PERIODIC")
                self.emit_event("decider.event", {"event": "FORCE.release"})
                return {"ok": True, "detail": {"released": True}}
            tier = payload["tier"]
            ttl_s = float(payload.get("ttl_s", 0.0))
            # ttl_s ≤ 0 = 保持到下一条命令（sticky）；>0 = 到期回落自主决策
            self._forced = True
            self._forced_tier = tier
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

    # ---- 冷却到期 ----

    def _expire_cooldowns(self, now_ms: float) -> None:
        expired = [b for b, dl in self.cooldowns.items() if now_ms >= dl]
        for b in expired:
            del self.cooldowns[b]
        if self.state == "COOLDOWN":
            if not self.cooldowns:
                self._enter("STABLE", self.reason)  # 全部支路冷却到期 → 回 STABLE
            # else 仍有支路在冷却 → 维持 COOLDOWN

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
            "force": {"active": self._forced, "tier": self._forced_tier,
                      "until_ms": self.forced_until_ms},  # R5：控制台倒计时/保持提示用
        }
