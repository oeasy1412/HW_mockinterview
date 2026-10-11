""":9300 控制面 server 半部（D1 裁决：server=中继与汇聚，不再驻决策器）。

职责：
- client 连接管理：hello 握手（merge_epoch 采纳）、ping/pong 心跳与 RTT 测量、
  client 状态推送接收（快照素材）；
- console 连接管理：role 握手、命令中继（FORCE_TIER/SET_PLACEMENT/INJECT_WEAK_NET →
  client）、BEGIN_RUN/END_RUN → sink 轮转、snapshot 1s/变更即推；
- ACK/placement 公告回灌 console + hub（fault.exec_ack 审计）。

心跳方向（D1 对调）：server 与 client 各自 1s ping 对端、对端回显。server 侧
HeartbeatTracker 驱动快照 client_connected 健康；client 侧同名组件喂 SafetyValve。
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Callable

from common.schema.placement import merge_epoch
from common.telemetry import make_event
from common.util.clock import MonoClock
from common.util.logging import get_logger

from .commands import console_command

log = get_logger("controlplane.control_ws")


class HeartbeatTracker:
    """ping/pong 配对与 miss 连击（§3 信号1 控制面源；>1s 记 miss 不入 EWMA）。"""

    def __init__(self, *, rtt_miss_ms: float = 1000.0) -> None:
        self._pending: dict[int, float] = {}
        self._miss = 0
        self._rtt_miss_ms = rtt_miss_ms
        self.last_rtt_ms: float | None = None
        self.last_rx_ms: float | None = None

    def on_ping_sent(self, seq: int, ts_ms: float) -> None:
        self._pending[seq] = ts_ms

    def on_pong(self, seq: int, ts_ms: float, now_ms: float) -> float | None:
        sent = self._pending.pop(seq, None)
        if sent is None:
            return None
        rtt = now_ms - sent
        if rtt > self._rtt_miss_ms:
            self._miss += 1
            return None
        self.last_rtt_ms = rtt
        self.last_rx_ms = now_ms
        self._miss = 0
        return rtt

    def on_pong_miss(self) -> None:
        self._miss += 1

    def reap_expired(self, now_ms: float, max_age_ms: float) -> int:
        """半开连接检测（B2-10）：清 _pending 中超龄 seq——每超龄拍记一次 miss 并
        移除过期项（顺治 _pending 无界增长）。返回清理条数（0=对端活着或无在途 ping）。"""
        expired = [seq for seq, ts in self._pending.items() if now_ms - ts > max_age_ms]
        for seq in expired:
            del self._pending[seq]
        if expired:
            self._miss += 1
        return len(expired)

    def on_any_rx(self, now_ms: float) -> None:
        """对端任意消息=活着的旁证（miss 只由本 tracker 的 ping 超时累计）。"""
        self.last_rx_ms = now_ms

    @property
    def miss_streak(self) -> int:
        return self._miss


class WsConn:
    """单连接发送封装：串行化 send + JSON 行协议。"""

    def __init__(self, ws) -> None:
        self.ws = ws
        self._lock = asyncio.Lock()

    async def send(self, obj: dict) -> None:
        blob = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        async with self._lock:
            await self.ws.send(blob)

    def try_send(self, obj: dict) -> None:
        """fire-and-forget（快照推送用；连接已死则静默丢弃）。"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self._guarded_send(obj))

    async def _guarded_send(self, obj: dict) -> None:
        try:
            await self.send(obj)
        except Exception:  # noqa: BLE001 - 连接已死静默丢，但留最低限度痕迹（B2-14③）
            log.debug("ws send dropped (dead conn)", exc_info=True)


class ControlWS:
    """挂载：Gateway.serve_control(control_ws.handler)。fsm 不存在（D1）——
    决策器在 client；本类只中继与汇聚。"""

    def __init__(self, *, clock: MonoClock | None = None) -> None:
        self._clock = clock or MonoClock()
        self._client: WsConn | None = None
        self._client_meta: dict = {}  # hello 内容
        self._consoles: set[WsConn] = set()
        self._tracker = HeartbeatTracker()
        self._ping_seq = 0
        self._known_epoch = 0  # 最近已知 client epoch（hello merge 基准）
        self._latest_state: dict = {}  # client "state" 推送原文
        self._started = time.monotonic()
        self._hub = None
        self._probe = None
        self._sink_rotate: Callable[[str, str, dict | None], Any] | None = None
        self._on_placement: Callable[[dict], Any] | None = None
        self._state_dirty = True

    # ---- 装配缝（联调阶段注入） ----

    def attach_hub(self, hub) -> None:
        self._hub = hub

    def attach_probe(self, prober) -> None:
        self._probe = prober

    def attach_sink_rotate(self, fn: Callable[[str, str, dict | None], Any]) -> None:
        """fn(action: "BEGIN_RUN"|"END_RUN", run_id: str, meta: dict|None)。"""
        self._sink_rotate = fn

    def attach_placement_sink(self, fn: Callable[[dict], Any]) -> None:
        """placement 公告 → server 侧数据面（BranchRouter.apply 由装配方接线）。"""
        self._on_placement = fn

    # ---- 连接处理 ----

    async def handler(self, ws) -> None:
        """首消息分流：{"t":"hello"}→client 角色；{"t":"role"}→console 角色。"""
        conn = WsConn(ws)
        try:
            first_raw = await ws.recv()
        except Exception:
            return
        try:
            first = json.loads(first_raw)
        except Exception:
            return
        if first.get("t") == "hello":
            await self._client_loop(conn, first)
        elif first.get("t") == "role" and first.get("role") == "console":
            await self._console_loop(conn)
        # 其余首消息：忽略并关闭

    async def _client_loop(self, conn: WsConn, hello: dict) -> None:
        self._client = conn
        self._client_meta = hello
        self._tracker.on_any_rx(self._clock.now_ms())
        merged = merge_epoch(self._known_epoch, int(hello.get("epoch", 0)))
        self._known_epoch = merged
        await conn.send({"t": "hello_ack", "epoch": merged})
        await self._hub_inject("fault.cmd_received", {"event": "hello", "session_id": hello.get("session_id"),
                                                      "epoch": merged})
        try:
            async for raw in conn.ws:
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                self._tracker.on_any_rx(self._clock.now_ms())
                await self._on_client_msg(conn, msg)
        except Exception:  # noqa: BLE001 - 断开属正常路径，debug 留痕（B2-14③）
            log.debug("client loop ended", exc_info=True)
        finally:
            if self._client is conn:
                self._client = None
                self._state_dirty = True

    async def _on_client_msg(self, conn: WsConn, msg: dict) -> None:
        t = msg.get("t")
        if t == "pong":
            rtt = self._tracker.on_pong(int(msg.get("seq", -1)), float(msg.get("ts", 0.0)),
                                        self._clock.now_ms())
            if rtt is not None and self._hub is not None:
                self._hub.inject(make_event("server", "net.rtt_ms",
                                            {"rtt_ctrl_ms": round(rtt, 3), "rtt_data_ms": None},
                                            clock=self._clock))
        elif t == "ping":  # client 发起的对 server 活性探测 → pong 携 server 单调钟
            # （F1/P0-B：client 以 server_ts − client_send_ts 采钟差；回显 client ts 已废）
            await conn.send({"t": "pong", "seq": msg.get("seq"), "ts": self._clock.now_ms()})
        elif t == "state":
            self._latest_state = msg.get("payload") or {}
            self._known_epoch = max(self._known_epoch, int(self._latest_state.get("epoch", 0)))
            self._state_dirty = True
        elif t == "placement":
            payload = msg.get("payload") or {}
            self._latest_state = {**self._latest_state, **{
                k: payload[k] for k in ("epoch", "tier", "assignments") if k in payload}}
            self._known_epoch = max(self._known_epoch, int(payload.get("epoch", 0)))
            self._state_dirty = True
            if self._on_placement is not None:
                asyncio.get_running_loop().create_task(_maybe_await(
                    self._on_placement, payload,
                    on_error=lambda exc: self._placement_failed(payload, exc)))
        elif t == "hello":  # 重连 hello（同一 socket 二次握手不合法，忽略）
            pass
        elif "resp" in msg:  # relayed 命令回执 → console + 审计
            await self._fanout_consoles(msg)
            if self._hub is not None:
                ok = msg.get("payload", {}).get("ok", True)
                self._hub.inject(make_event("server", "exec.ack" if ok else "exec.fail",
                                            {"req_id": msg.get("req_id"), **msg.get("payload", {})},
                                            clock=self._clock))
        elif "cmd" in msg:  # client 不应发命令；容错忽略
            pass

    def _placement_failed(self, payload: dict, exc: Exception) -> None:
        """B2-14：换档失败可观测——坏 placement/apply 异常此前被 _maybe_await
        整体吞掉（静默无操作、console 误以为已执行）。现 log.exception +
        hub.exec.fail（带异常摘要）。注意：本回调在 _maybe_await 的 except 内
        执行，log.exception 能取到原始 traceback。"""
        log.exception("placement apply failed (epoch=%s)", payload.get("epoch"))
        if self._hub is not None:
            self._hub.inject(make_event(
                "server", "exec.fail",
                {"phase": "placement_apply", "epoch": payload.get("epoch"),
                 "error": f"{type(exc).__name__}: {exc}"},
                clock=self._clock))

    async def _console_loop(self, conn: WsConn) -> None:
        self._consoles.add(conn)
        try:
            await conn.send({"push": "snapshot", "payload": self.build_snapshot()})
        except Exception:  # noqa: BLE001 - 同上：console 断开 debug 留痕
            log.debug("console snapshot send failed", exc_info=True)
        try:
            async for raw in conn.ws:
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                if msg.get("t") == "ping":
                    await conn.send({"t": "pong", "seq": msg.get("seq"), "ts": msg.get("ts")})
                elif msg.get("t") == "role":
                    continue
                elif "cmd" in msg:
                    resp = await self.console_command(msg)
                    await conn.send(resp)
        except Exception:  # noqa: BLE001 - 同上
            log.debug("console loop ended", exc_info=True)
        finally:
            self._state_dirty = True

    async def _fanout_consoles(self, msg: dict) -> None:
        for c in list(self._consoles):
            c.try_send(msg)

    async def _hub_inject(self, kind: str, value: dict) -> None:
        if self._hub is not None:
            self._hub.inject(make_event("server", kind, value, clock=self._clock))

    # ---- 命令入口（console → 中继/sink） ----

    async def console_command(self, msg: dict) -> dict:
        return await console_command(msg, self)

    # ---- 心跳与快照循环 ----

    _PONG_MISS_MAX_AGE_MS = 3000.0  # ping 无 pong 超龄阈值（B2-10 常量；3 拍容忍瞬时抖动）

    async def ping_loop(self) -> None:
        """1s 周期 ping client；>3s 无 pong → miss++（B2-10 接线：此前 on_pong_miss
        只有测试直调，半开连接下快照健康位说谎）。miss 素材供 §4.1 EV_SVR_DEAD，
        D1 下仅驱动快照健康位；安全阀判定在 client。"""
        while True:
            await asyncio.sleep(1.0)
            # 先清超龄 pending（client 掉线后也清理——防 dict 无界增长）
            self._tracker.reap_expired(self._clock.now_ms(), self._PONG_MISS_MAX_AGE_MS)
            if self._client is None:
                continue
            self._ping_seq += 1
            ts = self._clock.now_ms()
            self._tracker.on_ping_sent(self._ping_seq, ts)
            self._client.try_send({"t": "ping", "seq": self._ping_seq, "ts": ts})
            if self._probe is not None:
                # net.bw_probe 经 :9300 回灌 client（装配说明：SignalHub.on_probe 数据源）
                self._client.try_send({"t": "bw_probe", "payload": self._probe.snapshot()})

    async def snapshot_loop(self) -> None:
        """1s 或变更即推（§2.1）。"""
        last: str | None = None
        while True:
            await asyncio.sleep(0.25)
            snap = self.build_snapshot()
            blob = json.dumps(snap, sort_keys=True, ensure_ascii=False)
            if blob != last:
                await self._fanout_consoles({"push": "snapshot", "payload": snap})
                last = blob

    # ---- 状态出口 ----

    def relay_to_client(self, msg: dict) -> bool:
        if self._client is None:
            return False
        self._client.try_send(msg)
        return True

    def send_placement(self, patch_msg: dict) -> bool:
        """兼容缝：向 client 转发一条 placement 命令（D1 下仅 demo/管理用）。"""
        return self.relay_to_client(patch_msg)

    def note_client_state(self, payload: dict) -> None:
        """demo/测试直注 client 状态（同 "state" 推送语义）。"""
        self._latest_state = payload
        self._known_epoch = max(self._known_epoch, int(payload.get("epoch", 0)))
        self._state_dirty = True

    def build_snapshot(self) -> dict:
        st = self._latest_state
        probe = self._probe.snapshot() if self._probe is not None else {}
        rtt = self._tracker.last_rtt_ms
        snap = {
            "ts_ms": self._clock.now_ms(),
            "state": st.get("state", "UNKNOWN"),
            "tier": st.get("tier"),
            "epoch": st.get("epoch", self._known_epoch),
            "reason": st.get("reason"),
            "assignments": st.get("assignments", {}),
            "thresholds": st.get("thresholds", {}),
            "client_connected": self._client is not None,
            "uptime_s": round(time.monotonic() - self._started, 1),
            "rtt_ms": round(rtt, 1) if rtt is not None else None,
            "miss_streak": self._tracker.miss_streak,
            "bw": probe,
            "signals": self._hub.latest if self._hub is not None else {},
        }
        return snap

    @property
    def client_connected(self) -> bool:
        return self._client is not None

    @property
    def tracker(self) -> HeartbeatTracker:
        return self._tracker

    @property
    def console_count(self) -> int:
        return len(self._consoles)


async def _maybe_await(fn: Callable, *args,
                       on_error: Callable[[Exception], None] | None = None) -> None:
    """调用可能为协程的 fn。B2-14：异常不再静默——默认 log.exception；
    调用方可注入 on_error（如 placement 路径的 hub.exec.fail 上报）。"""
    try:
        r = fn(*args)
        if asyncio.iscoroutine(r):
            await r
    except Exception as exc:  # noqa: BLE001
        if on_error is not None:
            try:
                on_error(exc)
            except Exception:  # noqa: BLE001 - 观测面故障不得掩盖原始异常
                log.exception("placement error handler failed")
        else:
            log.exception("_maybe_await call failed")
