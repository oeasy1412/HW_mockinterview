"""TelemetryHub — :9301 网络入口 + server 本地 inject，扇出到订阅者（发布订阅模式）。
订阅者队列 >4096 视为慢消费者：丢最老 + dropped 计数。
"""

from __future__ import annotations

import asyncio
import threading
from typing import Iterable

from common.schema.telemetry import TelemetryEvent

MAX_QUEUE = 4096


class TelemetryHub:
    def __init__(self, max_queue: int = MAX_QUEUE, *,
                 loop: asyncio.AbstractEventLoop | None = None) -> None:
        # loop 与线程号在构造期钉死，inject 据此判跨线程
        self._loop = loop or asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self._subs: dict[asyncio.Queue, set[str] | None] = {}
        self._dropped = 0
        self._max_queue = max_queue
        self.latest: dict[str, dict] = {}  # kind → 最新 value（console 快照 bootstrap 用）

    def inject(self, ev: TelemetryEvent) -> None:
        """server 本地入口（不过网）；非 loop 线程经 call_soon_threadsafe 投递，消除跨线程写竞态。"""
        if threading.get_ident() != self._loop_thread:
            self._loop.call_soon_threadsafe(self._distribute, ev)
            return
        self._distribute(ev)

    async def publish(self, ev: TelemetryEvent, exclude: asyncio.Queue | None = None) -> None:
        """:9301 网络入口（exclude=发送者订阅队列，不回显）。"""
        self._distribute(ev, exclude=exclude)

    def _distribute(self, ev: TelemetryEvent, exclude: asyncio.Queue | None = None) -> None:
        v = ev.value
        self.latest[ev.kind] = v if isinstance(v, dict) else {"value": v}
        for q, kinds in list(self._subs.items()):
            if q is exclude:
                continue
            if kinds is not None and ev.kind not in kinds:
                continue
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()  # 丢最老
                    self._dropped += 1
                    q.put_nowait(ev)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    self._dropped += 1

    def subscribe_q(self, q: asyncio.Queue, kinds: set[str] | None = None) -> None:
        """注册外部自建队列（:9301 handler 用）。"""
        self._subs[q] = kinds

    def unsubscribe_q(self, q: asyncio.Queue) -> None:
        self._subs.pop(q, None)

    def subscribe(self, kinds: set[str] | None = None) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self._max_queue)
        self.subscribe_q(q, kinds)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.unsubscribe_q(q)

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def subscriber_count(self) -> int:
        return len(self._subs)


def hub_event_basics(ev: TelemetryEvent) -> dict:
    """订阅方通用摘要（日志行/快照共用）。"""
    return {"kind": ev.kind, "side": ev.side, "branch": ev.branch,
            "ts_ms": ev.ts_ms, "value": ev.value}


def kinds_of(names: Iterable[str]) -> set[str]:
    return set(names)
