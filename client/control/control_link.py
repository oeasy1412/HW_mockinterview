""":9300 控制面链路 client 半部（03 计划 §6.2；D1 裁决对调后的心跳方向）。

职责（装配说明遗留缝 #1 的逐条实现）：
- 连接 :9300、(重)连即发 hello{session_id, epoch, tier, reason}；hello_ack → fsm.on_hello_ack；
- 1s ping 循环（本端发起）：pong（携带 server 单调钟 ts）→ hub.on_pong(rtt) +
  valve.on_ping + executor 钟差（offset = server − client 单调 ms，8 样本中位数 →
  set_offset，健康度口径）；上轮 ping 未应答 → hub.on_ping_miss；
- server 侧 ping（对端活性探测）原样回显 pong；server ping_loop 附带 bw_probe 快照 →
  hub.on_probe（net.bw_probe 经 :9300 中继回灌，装配说明指定通道）；
- 收 {cmd,...}：INJECT_WEAK_NET 在 loop 线程执行（ttl 定时器需要 loop）；
  FORCE_TIER/SET_PLACEMENT 投 self.command_q 由 FSM 线程串行消化（router.apply 最长
  阻塞 800ms，不得卡 ping/pong），resp 附 req_id 回传（console request Promise 匹配）；
- fsm.describe() 变化即推 {t:"state"}（server 快照素材）；send_placement() 公告
  {t:"placement"}（server attach_placement_sink → ServerApplier.apply）；
- ws up/down → hub.on_control_ws（heartbeat_alive/dead 判据之一）。

线程模型：run() 在 app 主 loop；send_placement 可从任意线程调（call_soon_threadsafe）。
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import queue
from collections import deque
from typing import Any

import websockets

from common.util.clock import MonoClock
from common.util.logging import get_logger

log = get_logger("control.link")

RECONNECT_MAX_S = 30.0
PING_PERIOD_S = 1.0
STATE_TICK_S = 0.1
OFFSET_SAMPLES = 8

#: 经本链路中继到 client FSM/执行器的命令（其余命令在 server 本地处置）。
RELAY_CMDS = ("FORCE_TIER", "SET_PLACEMENT", "INJECT_WEAK_NET")


class ControlLink:
    """client → server :9300 控制通道（决策器宿主侧的收发与心跳）。"""

    def __init__(self, url: str, session_id: str, *, fsm: Any, hub: Any, valve: Any,
                 executor: Any, clock: MonoClock | None = None) -> None:
        self._url = url
        self._session_id = session_id
        self._fsm = fsm
        self._hub = hub
        self._valve = valve
        self._executor = executor
        self._clock = clock or MonoClock()
        # FORCE_TIER/SET_PLACEMENT 命令队列：app 的 FSM 线程 drain（串行化 FSM 变更）
        self.command_q: "queue.Queue[tuple[dict, concurrent.futures.Future]]" = queue.Queue()
        self._ws: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._send_lock = asyncio.Lock()
        self._up = False
        self._seq = 0
        self._pending_ping: tuple[int, float] | None = None
        self._linked_once = False
        self._offset_samples: deque[float] = deque(maxlen=OFFSET_SAMPLES)
        self._last_state_blob: str | None = None

    # ------------------------------------------------------------------ 生命周期

    async def run(self, *, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        backoff = 1.0
        while not stop.is_set():
            workers: tuple[asyncio.Task, ...] = ()
            try:
                async with websockets.connect(self._url, compression=None,
                                              max_size=None) as ws:
                    self._ws = ws
                    self._loop = asyncio.get_running_loop()
                    self._seq = 0
                    self._pending_ping = None
                    self._offset_samples.clear()
                    self._last_state_blob = None
                    self._up = True
                    await self._send(ws, self._hello())
                    self._hub.on_control_ws(True)
                    log.info("control link up: %s", self._url)
                    workers = (asyncio.create_task(self._ping_loop(ws, stop)),
                               asyncio.create_task(self._state_loop(ws, stop)),
                               asyncio.create_task(self._rx_loop(ws, stop)))
                    done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
                    for t in done:
                        exc = t.exception()
                        if exc is not None:
                            raise exc
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - 断链退避重连
                log.warning("control link down: %s: %s", type(e).__name__, e)
            finally:
                for t in workers:
                    t.cancel()
                if self._up:
                    self._up = False
                    self._hub.on_control_ws(False)
                self._ws = None
            if stop.is_set():
                break
            try:
                await asyncio.wait_for(stop.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * 2.0, RECONNECT_MAX_S)

    # ------------------------------------------------------------------ 心跳

    def _hello(self) -> dict:
        reason = getattr(self._fsm.reason, "value", None) or self._fsm.reason or "EV_PERIODIC"
        # F5：hello epoch 出口统一为 executor 已生效真相（安全阀高段重连不降级）；
        # executor 未装配时回退 fsm 视图
        ex = self._executor
        epoch = ex.epoch if ex is not None else self._fsm.epoch
        return {"t": "hello", "session_id": self._session_id,
                "epoch": int(epoch),
                "tier": self._fsm.placement.tier,
                "reason": reason}

    async def _ping_loop(self, ws: Any, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await asyncio.sleep(PING_PERIOD_S)
            if self._pending_ping is not None:
                self._hub.on_ping_miss()  # 上轮 ping 1s 无 pong
            self._seq += 1
            ts = self._clock.now_ms()
            self._pending_ping = (self._seq, ts)
            await self._send(ws, {"t": "ping", "seq": self._seq, "ts": ts})

    def _on_pong(self, msg: dict) -> None:
        seq = int(msg.get("seq", -1))
        pending = self._pending_ping
        now = self._clock.now_ms()
        if pending is None or seq != pending[0]:
            return
        self._pending_ping = None
        rtt = now - pending[1]  # RTT 用本端发收差（server ts 已换钟，不再参与）
        server_ts = float(msg.get("ts", 0.0))
        first_after_reconnect = not self._linked_once
        self._linked_once = True
        self._hub.on_pong(rtt)
        self._valve.on_ping()
        if first_after_reconnect:
            self._valve.on_link_up()  # 重连 + 首个 pong 往返成功 → re-arm（§5）
        # 钟差样本 = server_ts − client 发送时刻（server 单调 − client 单调，含单向
        # 上行偏差）；8 样本取中位喂 executor（健康度口径，F1：applied_ms 不再用钟差）
        self._offset_samples.append(server_ts - pending[1])
        if self._executor is not None and len(self._offset_samples) >= 3:
            mid = sorted(self._offset_samples)[len(self._offset_samples) // 2]
            self._executor.set_offset(mid)

    # ------------------------------------------------------------------ 收包

    async def _rx_loop(self, ws: Any, stop: asyncio.Event) -> None:
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except Exception:  # noqa: BLE001
                continue
            t = msg.get("t")
            if t == "pong":
                self._on_pong(msg)
            elif t == "ping":  # server 侧活性探测 → 原样回显
                await self._send(ws, {"t": "pong", "seq": msg.get("seq"),
                                      "ts": msg.get("ts")})
            elif t == "hello_ack":
                self._fsm.on_hello_ack(msg)
            elif t == "bw_probe":  # server BWProber 快照回灌（:9300 中继）
                p = msg.get("payload") or {}
                self._hub.on_probe(p.get("burst_mbps"), p.get("passive_mbps"),
                                   bool(p.get("fresh")))
            elif "cmd" in msg:
                await self._dispatch_command(ws, msg)

    async def _dispatch_command(self, ws: Any, msg: dict) -> None:
        cmd = msg["cmd"]
        payload = msg.get("payload") or {}
        rid = msg.get("req_id")
        if cmd == "INJECT_WEAK_NET":
            # loop 线程执行：ttl 到期定时器经 asyncio task（executor._ttl_expire）
            try:
                resp = self._executor.on_inject_weak_net(payload)
            except Exception as e:  # noqa: BLE001
                resp = {"resp": "nack", "payload": {"err": f"{type(e).__name__}: {e}"}}
            await self._send(ws, {**resp, "req_id": rid})
            return
        if cmd in ("FORCE_TIER", "SET_PLACEMENT"):
            fut: concurrent.futures.Future = concurrent.futures.Future()
            self.command_q.put(({"cmd": cmd, "payload": payload}, fut))
            try:
                resp = await asyncio.wrap_future(fut)
            except Exception as e:  # noqa: BLE001
                resp = {"resp": "nack", "payload": {"err": f"{type(e).__name__}: {e}"}}
            await self._send(ws, {**resp, "req_id": rid})
            return
        await self._send(ws, {"resp": "nack", "req_id": rid,
                              "payload": {"err": "unknown_cmd"}})

    # ------------------------------------------------------------------ 状态推送

    async def _state_loop(self, ws: Any, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await asyncio.sleep(STATE_TICK_S)
            desc = self._fsm.describe()
            blob = json.dumps(desc, sort_keys=True, ensure_ascii=False)
            if blob != self._last_state_blob:
                self._last_state_blob = blob
                await self._send(ws, {"t": "state", "payload": desc})

    # ------------------------------------------------------------------ 发送（跨线程）

    def send_placement(self, payload: dict) -> None:
        """placement 公告（任意线程）：server attach_placement_sink → ServerApplier。"""
        self._submit({"t": "placement", "payload": payload})

    def _submit(self, obj: dict) -> None:
        loop = self._loop
        if loop is None or not loop.is_running():
            return
        try:
            loop.call_soon_threadsafe(self._try_send, obj)
        except RuntimeError:
            pass  # loop 已退出

    def _try_send(self, obj: dict) -> None:
        ws = self._ws
        if ws is not None:
            asyncio.ensure_future(self._send(ws, obj))

    async def _send(self, ws: Any, obj: dict) -> None:
        blob = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            async with self._send_lock:
                await ws.send(blob)
        except Exception:  # noqa: BLE001 - 发送失败交由重连路径
            pass
