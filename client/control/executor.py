"""PlacementExecutor + SafetyValve + ControlLink（T10；client 进程执行半区）。

执行器 = 控制面半区（协议/epoch 守卫/C1-C6 复检/ACK 计时/注入命令）；绝不直接触碰
后端，一切切换经 router.apply。安全阀 = 3s 看门狗（不经决策器、不被冷却/命令阻塞）。
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

from pydantic import BaseModel

from common.ratelimit import WeakNetShaper  # noqa: F401  (仅类型引用；实例由装配方注入)
from common.schema.placement import (
    PlacementConfig, check_epoch_monotonic, merge_epoch,
)
from common.telemetry import wire_kind
from common.util.clock import MonoClock
from client.control.rule_shell import validate_only


class ExecutorConfig(BaseModel):
    heartbeat_timeout_s: float = 3.0
    watchdog_tick_ms: int = 500


class PlacementExecutor:
    def __init__(self, router: Any, telemetry: Any, cfg: ExecutorConfig, *,
                 shaper: Any | None = None, clock: MonoClock | None = None,
                 valve: "SafetyValve | None" = None,
                 hello_provider: Callable[[], dict] | None = None) -> None:
        self._router = router
        self._tel = telemetry
        self._cfg = cfg
        self._shaper = shaper
        self._clock = clock or MonoClock()
        self._valve = valve
        self.epoch: int = 0
        self.placement: PlacementConfig | None = None
        self._last_ack: dict | None = None
        self._offset_ms: float | None = None  # server_mono → client_mono（§6.2）
        self._ttl_task: asyncio.Task | None = None
        self.hello_provider = hello_provider or (lambda: {})

    # ---- epoch/placement 初始化（首连 hello 采纳） ----

    def adopt(self, placement: PlacementConfig) -> None:
        self.epoch = placement.epoch
        self.placement = placement

    def set_offset(self, server_mono_ms: float, client_mono_ms: float) -> None:
        self._offset_ms = client_mono_ms - server_mono_ms

    # ---- SET_PLACEMENT 入口（§6.1 六步） ----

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
        from client.control.rule_shell import validate_only as _vo
        try:
            merged = self._merge(patch, epoch, msg.get("reason", "EV_MANUAL"), origin_ts_ms)
        except Exception as e:
            code = "C1" if "C1" in str(e) else ("C2" if "C2" in str(e) else
                                                ("C5" if "C5" in str(e) else "schema"))
            return self._ack(msg, ok=False, err=f"violates_{code}", extra={"detail": str(e)})
        snap = self._snapshot_stub()
        violation = _vo(merged, snap, self._restrictions())
        if violation is not None:
            return self._ack(msg, ok=False, err=f"violates_{violation}")
        # 3) epoch 采纳
        self.epoch = epoch
        # 4) router.apply（阻塞至三支路原语完成）
        ack = self._router.apply(merged)
        self.placement = merged
        # 5) applied_ms = max(各支路) − 钟差（<0 → None + clock:unsynced）
        applied: float | None = None
        vals = [float(v) for v in (getattr(ack, "applied_ms", {}) or {}).values()
                if v is not None]
        if vals and self._offset_ms is not None:
            done_client_mono = self._clock.now_ms()  # apply 已返回=完成时刻
            applied = done_client_mono - (origin_ts_ms + self._offset_ms)
        if applied is not None and applied < 0:
            applied = None
        detail = dict(getattr(ack, "detail", {}) or {})
        if applied is None:
            detail["clock"] = "unsynced"
        # 6) ack 信封 + 遥测
        out = self._ack(msg, ok=bool(getattr(ack, "ok", True)), applied_ms=applied,
                        extra={"detail": detail})
        self._tel.emit("placement.changed", {
            "ok": out["payload"]["ok"], "epoch": epoch,
            "applied_ms": applied, "detail": detail})
        return out

    def _merge(self, patch: dict, epoch: int, reason: str, origin_ts_ms: float) -> PlacementConfig:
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
                               tier=cur.tier if cur else None)

    def _snapshot_stub(self):
        """executor 复检用最小快照（真实装配注入 SignalHub.snapshot）。"""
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

    # ---- INJECT_WEAK_NET（唯一合法的限速执行点；D7：WeakNetShaper.set_profile/clear） ----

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

    async def _ttl_expire(self, ttl_s: float) -> None:
        await asyncio.sleep(ttl_s)
        self._shaper.clear()

    # ---- 安全阀触发动作（§5；不需要网络，不经决策器） ----

    def trip_safety_valve(self) -> dict:
        valve_epoch = 0x8000_0000 | (self.epoch + 1)
        from common.schema.placement import l3_failback_placement
        cfg = l3_failback_placement(epoch=valve_epoch, origin_ts_ms=self._clock.now_ms(),
                                    pose_tier="c0")
        ack = self._router.fail_l3()  # 等价 router.apply(L3)：300ms 淡入/字幕锚定/句边界
        self.epoch = valve_epoch
        self.placement = cfg
        vals = [float(v) for v in (getattr(ack, "applied_ms", {}) or {}).values()]
        applied = max(vals) if vals else None
        self._tel.emit("placement.changed", {
            "ok": True, "epoch": valve_epoch, "reason": "EV_SVR_DEAD",
            "applied_ms": applied})
        out = {"resp": "ack", "epoch": valve_epoch, "payload": {
            "ok": True, "applied_ms": applied, "reason": "EV_SVR_DEAD"}}
        self._last_ack = out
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
        """单步检查（测试与 watchdog 共用）；触发返回 True。"""
        if self._degraded or self._last_rx_ms is None:
            return False
        if self._clock.now_ms() - self._last_rx_ms > self._timeout_s * 1000.0:
            self._degraded = True
            self._exec.trip_safety_valve()
            self._trip_count += 1
            return True
        return False

    async def _watch(self) -> None:
        while True:
            self.check()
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
