"""弱网整形参考实现（生产整形 = client.app._LinkShaper）。铁律：实例只允许挂数据面 :9000（先过 assert_media_only）。"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Awaitable, Callable, Literal

from .bucket import TokenBucket

_MAX_SLEEP_S = 0.1  # 单次 sleep 上限：改档/关闭及时生效


async def _drain(
    bucket: TokenBucket, n_bytes: int, *, sleep: Callable[[float], Awaitable[None]],
    wait_ms: list[float],
) -> None:
    """按容量分块取令牌，块 ≤ capacity 恒可满足；单次 sleep ≤0.1s 保改档/关闭及时生效。"""
    remaining = n_bytes
    chunk_max = max(1, int(bucket.capacity_bytes))
    while remaining > 0:
        chunk = min(remaining, chunk_max)
        w = bucket.acquire_wait(chunk)
        if w > 0.0:
            wait_ms.append(min(w, _MAX_SLEEP_S) * 1000.0)
            await sleep(min(w, _MAX_SLEEP_S))
            continue
        remaining -= chunk


class WeakNetShaper:
    """数据面发送装饰器（生产同款语义在 client.app._LinkShaper）：串行化发送（队头阻塞有意，串行链路物理近似）。"""

    def __init__(
        self,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        self._sleep = sleep
        self._clock = clock
        self._random = random_fn
        self._bucket: TokenBucket | None = None
        self._latency_ms = 0.0
        self._jitter_ms = 0.0
        self._loss_pct = 0.0
        self._latency_direction: Literal["up", "down", "both"] = "both"
        self._lock = asyncio.Lock()
        self._inflight = 0
        self._sent_bytes = 0
        self._dropped_msgs = 0
        self._dropped_bytes = 0
        self._token_wait_ms_cum = 0.0
        self._backlog_bytes = 0
        self._backlog_items = 0

    def set_profile(
        self,
        rate_mbps: float | None = None,
        latency_ms: float = 0.0,
        jitter_ms: float = 0.0,
        loss_pct: float = 0.0,
        latency_direction: Literal["up", "down", "both"] = "both",
    ) -> None:
        """INJECT_WEAK_NET 执行体：rate 只限上行；None/0/负=清限速；复用 set_rate 保连续改档不回满突发。"""
        if rate_mbps is not None and rate_mbps > 0:
            if self._bucket is not None:
                self._bucket.set_rate(rate_mbps * 1e6)
            else:
                self._bucket = TokenBucket(rate_mbps * 1e6, clock=self._clock)
        else:
            self._bucket = None
        self._latency_ms = latency_ms
        self._jitter_ms = jitter_ms
        self._loss_pct = loss_pct
        self._latency_direction = latency_direction

    def clear(self) -> None:
        self.set_profile()

    async def send(self, ws_send: Callable[[bytes], Awaitable[None]], data: bytes) -> None:
        """串行化发送（队头阻塞有意）。丢包→计入 stats 不发出。"""
        async with self._lock:
            self._inflight += 1
            try:
                if self._loss_pct > 0 and self._random() * 100.0 < self._loss_pct:
                    self._dropped_msgs += 1
                    self._dropped_bytes += len(data)
                    return
                if self._bucket is not None and len(data) > 0:
                    wait_ms: list[float] = []
                    await _drain(self._bucket, len(data), sleep=self._sleep, wait_ms=wait_ms)
                    self._token_wait_ms_cum += sum(wait_ms)
                if self._latency_direction in ("both", "up"):
                    jitter = (self._random() * 2.0 - 1.0) * self._jitter_ms
                    delay_ms = max(0.0, self._latency_ms + jitter)
                    if delay_ms > 0:
                        await self._sleep(delay_ms / 1000.0)
                await ws_send(data)
                self._sent_bytes += len(data)
            finally:
                self._inflight -= 1

    # --- WS 积压记账（监测信号 3：ws.backlog_bytes 遥测源） ---

    def note_enqueued(self, n_bytes: int) -> None:
        """上层发送队列入队记账。"""
        self._backlog_bytes += n_bytes
        self._backlog_items += 1

    def note_flushed(self, n_bytes: int) -> None:
        """实际写出后记账；负数 → ValueError。"""
        if n_bytes < 0:
            raise ValueError(f"n_bytes must be >= 0, got {n_bytes}")
        self._backlog_bytes -= n_bytes
        self._backlog_items -= 1

    @property
    def backlog_bytes(self) -> int:
        return self._backlog_bytes

    @property
    def backlog_items(self) -> int:
        return self._backlog_items

    def stats(self) -> dict:
        return {
            "sent_bytes": self._sent_bytes,
            "dropped_msgs": self._dropped_msgs,
            "dropped_bytes": self._dropped_bytes,
            "queued": self._inflight,
            "token_wait_ms_cum": self._token_wait_ms_cum,
            "backlog_bytes": self._backlog_bytes,
            "backlog_items": self._backlog_items,
        }
