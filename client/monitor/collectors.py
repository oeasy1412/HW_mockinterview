"""采集器：积压采样（200ms 采样 → 1s 窗 max）与主机统计（psutil，2s）。"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from common.util.clock import MonoClock
from .reporter import TelemetryClient


class BacklogSampler:
    """queue_depth() -> (frames, bytes) 每 sample_ms 采样一次；1s 窗口取 max 后
    emit ws.backlog_bytes {side, frames_max, bytes_max}。"""

    def __init__(self, queue_depth: Callable[[], tuple[int, int]],
                 reporter: TelemetryClient, sample_ms: int = 200, *,
                 side: str = "client", window_ms: float = 1000.0,
                 sleep: Callable[[float], Any] = asyncio.sleep,
                 clock: MonoClock | None = None) -> None:
        self._queue_depth = queue_depth
        self._reporter = reporter
        self._sample_ms = sample_ms
        self._side = side
        self._window_ms = window_ms
        self._sleep = sleep
        self._clock = clock or MonoClock()
        self._frames_max = 0
        self._bytes_max = 0
        self._win_start = self._clock.now_ms()

    def _sample_once(self) -> None:
        try:
            frames, nbytes = self._queue_depth()
            self._frames_max = max(self._frames_max, int(frames))
            self._bytes_max = max(self._bytes_max, int(nbytes))
        except StopIteration:
            return
        except Exception:
            pass  # 数据面未就绪：按 0 处理
        now = self._clock.now_ms()
        if now - self._win_start >= self._window_ms:
            self._reporter.emit("ws.backlog_bytes", {
                "side": self._side, "frames_max": self._frames_max,
                "bytes_max": self._bytes_max,
            })
            self._frames_max = self._bytes_max = 0
            self._win_start = now

    async def run(self, *, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        while not stop.is_set():
            self._sample_once()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._sample_ms / 1000.0)
            except asyncio.TimeoutError:
                pass


class HostStats:
    """psutil cpu/mem/net_bps（2s）；battery 同周期采集——sensors_battery 缺失/异常
    （台式机常态）返回 None 不发射（防御式，schema 已含 host.battery_pct）。"""

    def __init__(self, reporter: TelemetryClient, period_s: float = 2.0, *,
                 sleep: Callable[[float], Any] = asyncio.sleep,
                 psutil_mod=None, clock: MonoClock | None = None) -> None:
        self._reporter = reporter
        self._period = period_s
        self._sleep = sleep
        self._clock = clock or MonoClock()  # 同会话单一 mono 基（app 注入，禁自建兜底漂移）
        if psutil_mod is None:
            import psutil as psutil_mod
        self._psutil = psutil_mod
        self._last_io = None
        self._last_t = 0.0

    def sample_once(self) -> None:
        p = self._psutil
        cpu = p.cpu_percent(interval=None)
        mem = p.virtual_memory().percent
        io = p.net_io_counters()
        now = self._clock.now_ms()
        net_bps = 0.0
        if self._last_io is not None and now > self._last_t:
            dt = (now - self._last_t) / 1000.0
            net_bps = ((io.bytes_sent - self._last_io.bytes_sent)
                       + (io.bytes_recv - self._last_io.bytes_recv)) * 8.0 / dt
        self._last_io, self._last_t = io, now
        self._reporter.emit("host.cpu_pct", float(cpu))
        self._reporter.emit("host.mem_pct", float(mem))
        self._reporter.emit("host.net_bps", float(net_bps))
        try:
            bat = p.sensors_battery()
        except Exception:
            bat = None  # 平台不支持/驱动异常：视为无电池
        if bat is not None and bat.percent is not None:
            self._reporter.emit("host.battery_pct", round(float(bat.percent), 1))

    async def run(self, *, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        while not stop.is_set():
            self.sample_once()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._period)
            except asyncio.TimeoutError:
                pass
