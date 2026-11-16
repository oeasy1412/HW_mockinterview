"""单调毫秒钟 + 墙钟伴随。ts_ms 全系统唯一时间口径（遥测/ACK.applied_ms/帧时间戳）。"""

from __future__ import annotations

import threading
import time
from typing import Callable


class MonoClock:
    """单调毫秒钟（进程起点≈0），clock 可注入；wall 偏移构造时取一次并冻结。"""

    def __init__(
        self,
        *,
        time_fn: Callable[[], float] = time.perf_counter,
        wall_fn: Callable[[], float] = time.time,
    ) -> None:
        self._time_fn = time_fn
        self._wall_fn = wall_fn
        self._t0 = time_fn()
        self._offset_ms = wall_fn() * 1000.0 - (time_fn() - self._t0) * 1000.0

    def now_ms(self) -> float:
        """单调毫秒，进程起点≈0。"""
        return (self._time_fn() - self._t0) * 1000.0

    def wall_ms(self) -> float:
        """epoch 毫秒（time.time()*1000）。"""
        return self._wall_fn() * 1000.0

    def offset_ms(self) -> float:
        """wall_ms - now_ms 常数偏移（构造时冻结），遥测 SDK 对齐用。"""
        return self._offset_ms

    def to_wall_ms(self, mono_ms: float) -> float:
        """mono_ms + offset_ms。"""
        return mono_ms + self._offset_ms


def ewma(prev: float | None, value: float, alpha: float) -> float:
    """prev is None → value；否则 alpha*value+(1-alpha)*prev。0<alpha<=1 否则 ValueError。"""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if prev is None:
        return value
    return alpha * value + (1.0 - alpha) * prev


def sleep_until(halt: threading.Event, clock: MonoClock, deadline_ms: float) -> None:
    """采集节流：到 deadline 前 ≤50ms 步长可中断睡眠，halt 置位即退。
    踩坑：Windows Event.wait 粒度 15ms（实测 drift 15%），勿用 wait 实现节流。"""
    while not halt.is_set():
        remaining = (deadline_ms - clock.now_ms()) / 1000.0
        if remaining <= 0.0:
            return
        time.sleep(min(remaining, 0.05))
