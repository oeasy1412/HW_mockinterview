"""TelemetryClient — :9301 单向上报器：线程安全 emit（queue.Queue 桥接 asyncio），断链事件入 ring 512、重连退避 1..30s 后按序补发。
seq 每端独立单调；ring 溢出丢最老计 dropped。"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from collections import deque
from typing import Any, Callable

import websockets

from common.schema.telemetry import TelemetryEvent
from common.telemetry import make_event
from common.util.clock import MonoClock
from common.util.logging import get_logger

RING_CAP = 512
OUTQ_CAP = 4096

log = get_logger("telemetry.client")


class TelemetryClient:
    def __init__(self, url: str, side: str = "client", *,
                 session_id: str | None = None,
                 clock: MonoClock | None = None,
                 on_event: Callable[[TelemetryEvent], None] | None = None,
                 local_sink: Callable[[TelemetryEvent], None] | None = None) -> None:
        """on_event：:9301 下行（server 侧遥测回灌 SignalHub）——联调装配缝。
        local_sink：本端事件同步出口（emit 线程内直调，喂 client 本地 SignalHub）。"""
        self._url = url
        self._side = side
        self._session = session_id
        self._clock = clock or MonoClock()
        self._q: queue.Queue = queue.Queue(maxsize=OUTQ_CAP)
        self._ring: deque = deque(maxlen=RING_CAP)
        self._seq = 0
        self._lock = threading.Lock()
        self._dropped = 0
        self._connected = False
        self._on_event = on_event
        self._local_sink = local_sink

    # ---- 生产侧（任意线程） ----

    def emit(self, kind: str, value: Any, branch: str | None = None) -> None:
        with self._lock:
            seq = self._seq
            self._seq += 1
        ev = make_event(self._side, kind, value, branch, seq=seq,
                        session_id=self._session, clock=self._clock)
        if kind == "placement.changed":  # R2 观测：切换遥测曾因批量帧解析丢失，低频留痕
            log.info("client emit placement.changed seq=%s ok=%s", seq,
                     value.get("ok") if isinstance(value, dict) else "?")
        sink = self._local_sink
        if sink is not None:
            try:
                sink(ev)
            except Exception:  # noqa: BLE001 - 监测面故障不阻塞生产侧
                pass
        try:
            self._q.put_nowait(ev)
        except queue.Full:
            try:
                self._q.get_nowait()  # 丢最老保新
                self._dropped += 1
                self._q.put_nowait(ev)
            except queue.Empty:
                self._dropped += 1

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def connected(self) -> bool:
        return self._connected

    # ---- 消费侧（run 协程） ----

    def _drain_outq(self) -> list:
        out: list = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                break
        return out

    def _to_ring(self, evs: list) -> None:
        for ev in evs:
            if len(self._ring) == RING_CAP:
                self._dropped += 1
            self._ring.append(ev)

    async def _send_batch(self, ws, evs: list) -> None:
        if not evs:
            return
        blob = "\n".join(ev.model_dump_json() for ev in evs) + "\n"
        await ws.send(blob)

    async def run(self, *, stop: asyncio.Event | None = None) -> None:
        """重连退避 1..30s；断链缓冲入 ring，重连先补发 ring 再发新事件。
        挂 on_event 时并行收下行（server → client 遥测回灌）。"""
        backoff = 1.0
        stop = stop or asyncio.Event()
        while not stop.is_set():
            rx_task: asyncio.Task | None = None
            try:
                async with websockets.connect(self._url, max_queue=64) as ws:
                    self._connected = True
                    backoff = 1.0
                    replay = list(self._ring)
                    self._ring.clear()
                    await self._send_batch(ws, replay)
                    if self._on_event is not None:
                        rx_task = asyncio.create_task(self._rx_loop(ws))
                    while not stop.is_set():
                        evs = self._drain_outq()
                        if not evs:
                            await asyncio.sleep(0.05)
                            continue
                        await self._send_batch(ws, evs)
            except Exception:
                self._connected = False
                self._to_ring(self._drain_outq())
                try:
                    await asyncio.wait_for(stop.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, 30.0)
            finally:
                if rx_task is not None:
                    rx_task.cancel()
                self._connected = False
                self._to_ring(self._drain_outq())

    async def _rx_loop(self, ws) -> None:
        """:9301 下行泵：hub 扇出的 server 侧事件 → on_event 回调（装配喂 SignalHub）。"""
        async for raw in ws:
            for line in str(raw).split("\n"):
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = TelemetryEvent.model_validate_json(line)
                except Exception:  # noqa: BLE001
                    continue
                try:
                    self._on_event(ev)
                except Exception:  # noqa: BLE001
                    pass


def event_to_line(ev) -> str:
    """单行 JSON（假 server 测试与调试用）。"""
    return ev.model_dump_json() + "\n"


def parse_line(raw: str | bytes) -> dict:
    """JSON 行 → dict。"""
    return json.loads(raw)
