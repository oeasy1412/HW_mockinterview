"""PlacementExecutor + SafetyValve（client 进程执行半区）。
执行器 = 控制面半区（协议/epoch 守卫/C1-C6 复检/ACK 计时/注入命令），绝不直接触碰后端、一切切换经 router.apply；安全阀 = 3s 看门狗，不经决策器、不被冷却/命令阻塞。"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

from pydantic import BaseModel

from common.schema.placement import PlacementConfig, check_epoch_monotonic
from common.telemetry import wire_kind
from common.util.logging import get_logger
log = get_logger("control.executor")  # R2 观测
from common.util.clock import MonoClock
from client.control.rule_shell import validate_only


def ack_to_fsm(raw: dict) -> dict:
    """执行器信封 → FSM 扁平 {epoch, ok, applied_ms, detail, error}（信封翻译唯一实现；wire 信封形状不变，control_link 发送路径不受影响）。"""
    payload = raw.get("payload", {}) or {}
    return {"epoch": raw.get("epoch", -1),
            "ok": bool(payload.get("ok", raw.get("resp") == "ack")),
            "applied_ms": payload.get("applied_ms"),
            "detail": payload.get("detail", {}),
            "error": payload.get("err")}


class ExecutorConfig(BaseModel):
    heartbeat_timeout_s: float = 3.0
    watchdog_tick_ms: int = 500


class PlacementExecutor:
    def __init__(self, router: Any, telemetry: Any, cfg: ExecutorConfig, *,
                 shaper: Any | None = None, clock: MonoClock | None = None,
                 valve: "SafetyValve | None" = None,
                 hello_provider: Callable[[], dict] | None = None,
                 restrictions_provider: Callable[[], dict] | None = None) -> None:
        self._router = router
        self._tel = telemetry
        self._cfg = cfg
        self._shaper = shaper
        self._clock = clock or MonoClock()
        self._valve = valve
        self.epoch: int = 0
        self.placement: PlacementConfig | None = None
        self._last_ack: dict | None = None
        self._offset_ms: float | None = None  # server 钟 − client 钟（健康度观测）
        self._ttl_task: asyncio.Task | None = None
        # 安全阀生效后回调（FSM epoch/placement 同步的唯一接线点；app 装配
        # on_valve_applied=fsm.on_valve_applied；None=未装配，阀后不回调）
        self.on_valve_applied: Callable[[PlacementConfig], None] | None = None
        # NEXT_QUESTION 落地回调（题库轮换：app 装配注入；None=未装配 → nack）
        self.next_question_handler: Callable[[dict], dict] | None = None
        self.hello_provider = hello_provider or (lambda: {})
        # DEV 过载限制位来源（装配期参数化，不走 monkey-patch；None=内建全-None）
        self._restrictions_provider = restrictions_provider

    # ---- epoch/placement 初始化（首连 hello 采纳） ----

    def adopt(self, placement: PlacementConfig) -> None:
        self.epoch = placement.epoch
        self.placement = placement

    def set_offset(self, offset_ms: float) -> None:
        """钟差健康度：offset = server 单调钟 − client 单调钟（中位样本，含单向
        上行传输偏差）；仅作观测/对账口径，不参与 applied_ms 计算。"""
        self._offset_ms = float(offset_ms)

    # ---- SET_PLACEMENT 入口（六步：epoch 守卫→合并→复检→应用→计时→ack） ----

    def on_set_placement(self, msg: dict) -> dict:
        epoch = int(msg["epoch"])
        patch = msg.get("patch") or msg.get("payload", {}).get("patch")
        origin_ts_ms = float(msg.get("origin_ts_ms",
                                    msg.get("payload", {}).get("origin_ts_ms", 0.0)))
        # 1) epoch 守卫：旧→nack；同 epoch 幂等→重放上一次 ack
        if self.placement is not None:
            if epoch == self.epoch and self._last_ack is not None:
                return self._last_ack
            try:
                check_epoch_monotonic(self.epoch, epoch)
            except Exception:
                return self._ack(msg, ok=False, err="stale_epoch",
                                 extra={"epoch_current": self.epoch})
        # 2) C1-C6 本地复检（schema 校验 + rule_shell.validate_only 双保险）
        try:
            merged = self._merge(patch, epoch, msg.get("reason", "EV_MANUAL"), origin_ts_ms,
                                 msg.get("tier") or msg.get("payload", {}).get("tier"))
        except Exception as e:
            code = "C1" if "C1" in str(e) else ("C2" if "C2" in str(e) else
                                                ("C5" if "C5" in str(e) else "schema"))
            return self._ack(msg, ok=False, err=f"violates_{code}", extra={"detail": str(e)})
        snap = self._snapshot_stub()
        violation = validate_only(merged, snap,
                        (self._restrictions_provider or self._restrictions)())
        if violation is not None:
            return self._ack(msg, ok=False, err=f"violates_{violation}")
        # 3) epoch 采纳
        self.epoch = epoch
        # 4) router.apply（阻塞至三支路原语完成）；placement 真相 = router 生效态
        # （回滚/失败时 router 保留旧档，executor 不得抢记未生效 merged）
        ack = self._router.apply(merged)
        if getattr(ack, "ok", True):
            self.placement = merged
        else:
            self.placement = self._router.placement
            detail_fb = dict(getattr(ack, "detail", {}) or {})
            eff = self._router.placement
            detail_fb["effective_epoch"] = int(eff.epoch)
            detail_fb["effective_tier"] = eff.tier
            ack.detail = detail_fb
        # 5) applied_ms = done − origin 同钟基直减（生产所有 patch 的 origin_ts_ms
        # 均为 client mono（decider._mk_placement），offset 不掺入计算，仅作健康度）
        applied: float | None = None
        vals = [float(v) for v in (getattr(ack, "applied_ms", {}) or {}).values()
                if v is not None]
        if vals:
            applied = self._clock.now_ms() - origin_ts_ms  # apply 已返回=完成时刻
        detail = dict(getattr(ack, "detail", {}) or {})
        if applied is not None and applied < 0:
            applied = None  # 仅异常输入（origin 在未来）可为负 → 不发布
            detail["clock"] = "future_origin"
        elif self._offset_ms is None:
            detail["clock"] = "unsynced"  # 信息性标记（不 gate applied）
        # 6) ack 信封 + 遥测
        out = self._ack(msg, ok=bool(getattr(ack, "ok", True)), applied_ms=applied,
                        extra={"detail": detail})
        self._tel.emit("placement.changed", {
            "ok": out["payload"]["ok"], "epoch": epoch,
            "applied_ms": applied, "detail": detail})
        return out

    def _merge(self, patch: dict, epoch: int, reason: str, origin_ts_ms: float,
               tier: str | None = None) -> PlacementConfig:
        from client.control.events import BRANCHES
        cur = self.placement
        asg = {}
        for b in BRANCHES:
            base = cur.assignments[b].model_dump() if cur else \
                {"side": "server", "tier": {"pose": "c2", "asr": "paraformer-large-int8",
                                            "score": "laya-322M"}[b],
                 "params": {"fps": 15, "preset": "320x240"} if b == "pose" else {}}
            if b in patch:
                incoming = patch[b]
                if isinstance(incoming, dict):
                    base.update(incoming)
                else:
                    base = incoming.model_dump()
            asg[b] = base
        return PlacementConfig(epoch=epoch, assignments=asg,
                               reason=reason, origin_ts_ms=origin_ts_ms,
                               tier=tier or (cur.tier if cur else None))

    def _snapshot_stub(self):
        """复检用开放快照（bw=99）：生产装配有意保留 stub——回环短突发喂带宽预算会
        nack 风暴（见 app.py 装配缝说明），决策器仍用真实 hub 快照。"""
        from common.costmodel.solver import BranchLoad, MonitorSnapshot
        return MonitorSnapshot(rtt_ewma_ms=0.0, bw_ewma_mbps=99.0, backlog_bytes=0,
                               branch={"pose": BranchLoad(L_local_ms=0.0, L_remote_ms=0.0),
                                       "asr": BranchLoad(L_local_ms=0.0, L_remote_ms=0.0),
                                       "score": BranchLoad(L_local_ms=0.0, L_remote_ms=0.0)})

    def _restrictions(self) -> dict:
        return {"pose": None, "asr": None, "score": None}

    def _ack(self, msg: dict, ok: bool, err: str | None = None,
             applied_ms: float | None = None, extra: dict | None = None) -> dict:
        payload: dict = {"ok": ok}
        if applied_ms is not None:
            payload["applied_ms"] = applied_ms
        if err:
            payload["err"] = err
        payload.update(extra or {})
        out = {"resp": "ack" if ok else "nack", "epoch": int(msg.get("epoch", -1)),
               "payload": payload}
        if ok:
            self._last_ack = out
        return out

    # ---- INJECT_WEAK_NET（唯一合法的限速执行点：WeakNetShaper.set_profile/clear） ----

    def on_inject_weak_net(self, payload: dict) -> dict:
        if self._shaper is None:
            return {"resp": "nack", "payload": {"err": "shaper_not_attached"}}
        rate = float(payload.get("rate_mbps", 0.0))
        ttl_s = float(payload.get("ttl_s", 0.0))
        if self._ttl_task is not None:
            self._ttl_task.cancel()
            self._ttl_task = None
        if rate <= 0:
            self._shaper.clear()  # 显式解除（rate_mbps=0 约定；schema gt=0 之外的自定义语义）
            out = {"resp": "ack", "payload": {"ok": True, "cleared": True}}
        else:
            self._shaper.set_profile(rate_mbps=rate,
                                     latency_ms=float(payload.get("latency_ms", 0.0)),
                                     jitter_ms=float(payload.get("jitter_ms", 0.0)),
                                     loss_pct=float(payload.get("loss_pct", 0.0)))
            out = {"resp": "ack", "payload": {"ok": True, "rate_mbps": rate}}
            if ttl_s > 0:
                self._ttl_task = asyncio.get_running_loop().create_task(self._ttl_expire(ttl_s))
        self._tel.emit("fault.inject", {"rate_mbps": rate, "ttl_s": ttl_s})
        return out

    # ---- NEXT_QUESTION（题库轮换：出题与评分共用一个"当前题"游标） ----

    def on_next_question(self, payload: dict) -> dict:
        if self.next_question_handler is None:
            return {"resp": "nack", "payload": {"err": "next_question 未装配"}}
        try:
            return {"resp": "ack", "payload": self.next_question_handler(payload)}
        except Exception as e:  # noqa: BLE001
            return {"resp": "nack", "payload": {"err": f"{type(e).__name__}: {e}"}}

    async def _ttl_expire(self, ttl_s: float) -> None:
        await asyncio.sleep(ttl_s)
        # 走命令同一路径解除：shaper 清除 + fault.inject(0) 事件照发，控制台徽章才能同步消失
        await self.on_inject_weak_net({"rate_mbps": 0.0, "ttl_s": 0.0})


    # ---- 安全阀触发动作（不需要网络，不经决策器） ----

    def trip_safety_valve(self) -> dict:
        """生效真相 = router.fail_l3 返回与 router.placement（executor 不自算双源）；ok 时经 on_valve_applied 同步给 FSM。"""
        ack = self._router.fail_l3(origin_ts_ms=self._clock.now_ms())
        cfg = self._router.placement
        self.epoch = cfg.epoch
        self.placement = cfg
        vals = [float(v) for v in (getattr(ack, "applied_ms", {}) or {}).values()
                if v is not None]
        applied = max(vals) if vals else None
        ok = bool(getattr(ack, "ok", True))
        detail = dict(getattr(ack, "detail", {}) or {})
        self._tel.emit("placement.changed", {
            "ok": ok, "epoch": cfg.epoch, "reason": "EV_SVR_DEAD",
            "applied_ms": applied, "detail": detail})
        if not ok:
            self._tel.emit("exec.fail", {"epoch": cfg.epoch, "reason": "EV_SVR_DEAD",
                                         "detail": detail})
        out = {"resp": "ack" if ok else "nack", "epoch": cfg.epoch, "payload": {
            "ok": ok, "applied_ms": applied, "reason": "EV_SVR_DEAD", "detail": detail}}
        if ok:
            self._last_ack = out
            if self.on_valve_applied is not None:
                self.on_valve_applied(cfg)
        return out


class SafetyValve:
    """3s 看门狗：now − last_ping_rx > timeout → 触发一次（single-shot）；degraded 期
    不重复；重连且首个 pong 往返成功 → re-arm。"""

    def __init__(self, executor: PlacementExecutor, timeout_s: float = 3.0,
                 tick_ms: int = 500, *,
                 clock: MonoClock | None = None) -> None:
        self._exec = executor
        self._timeout_s = timeout_s
        self._tick_ms = tick_ms
        self._clock = clock or MonoClock()
        self._last_rx_ms: float | None = None
        self._degraded = False
        self._trip_count = 0
        self._task: asyncio.Task | None = None

    def on_ping(self) -> None:
        self._last_rx_ms = self._clock.now_ms()

    def on_link_up(self) -> None:
        """重连 + 首个 ping 往返成功后 re-arm（调用方在 pong 收到后调用）。"""
        self._degraded = False
        self._last_rx_ms = self._clock.now_ms()

    @property
    def degraded(self) -> bool:
        return self._degraded

    @property
    def trip_count(self) -> int:
        return self._trip_count

    def check(self) -> bool:
        """单步检查（测试与 watchdog 共用）；触发返回 True（同步执行 trip）。"""
        if self._should_trip():
            log.warning("TEMP-DEBUG SAFETY VALVE TRIP (last_rx=%.0f now=%.0f)",
                        self._last_rx_ms or -1, self._clock.now_ms())
            self._degraded = True
            self._exec.trip_safety_valve()
            self._trip_count += 1
            return True
        return False

    def _should_trip(self) -> bool:
        """超时未收到 ping 且未降级 → 应触发。"""
        return not self._degraded and self._last_rx_ms is not None \
            and self._clock.now_ms() - self._last_rx_ms > self._timeout_s * 1000.0

    async def _watch(self) -> None:
        while True:
            if self._should_trip():
                # trip_safety_valve→fail_l3 为纯阻塞调用（最长 ~800ms），挪工作线程防钉死主 loop
                self._degraded = True
                await asyncio.to_thread(self._exec.trip_safety_valve)
                self._trip_count += 1
            await asyncio.sleep(self._tick_ms / 1000.0)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._watch())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
