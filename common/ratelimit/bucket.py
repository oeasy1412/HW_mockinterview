"""字节令牌桶（clock 为测试注入缝，关键词-only 不改文档签名）。"""

from __future__ import annotations

import time
from typing import Callable

_MTU_BYTES = 1500.0
_EPS = 1e-9  # 令牌比较容差：单调钟 float 漂移可致 tokens 差 1e-12 卡死微等待


class TokenBucket:
    """字节令牌桶：速率=字节/秒，容量=突发上限（缺省 max(1500, 50ms×速率)）；acquire_wait 只查询+扣减不睡眠。"""

    def __init__(
        self,
        rate_bps: float,
        burst_bytes: float | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_bps < 0:
            raise ValueError(f"rate_bps must be >= 0, got {rate_bps}")
        self._rate = float(rate_bps)
        self._capacity = (
            float(burst_bytes) if burst_bytes is not None
            else max(_MTU_BYTES, self._rate / 8.0 * 0.05)
        )
        self._clock = clock
        self._tokens = self._capacity  # 满桶起步
        self._last = clock()

    @property
    def rate_bps(self) -> float:
        return self._rate

    @property
    def capacity_bytes(self) -> float:
        return self._capacity

    def set_rate(self, rate_bps: float, *, burst_bytes: float | None = None) -> None:
        """运行时改档（INJECT_WEAK_NET）；已积累令牌按新容量 clamp，不清零（连续限速不突跳）。"""
        if rate_bps < 0:
            raise ValueError(f"rate_bps must be >= 0, got {rate_bps}")
        self._refill()
        self._rate = float(rate_bps)
        self._capacity = (
            float(burst_bytes) if burst_bytes is not None
            else max(_MTU_BYTES, self._rate / 8.0 * 0.05)
        )
        self._tokens = min(self._tokens, self._capacity)

    def _refill(self) -> None:
        now = self._clock()
        dt = max(0.0, now - self._last)
        self._last = now
        if self._rate > 0:
            # rate_bps 为比特/秒，令牌以字节计 → dt * rate/8
            self._tokens = min(self._capacity, self._tokens + dt * self._rate / 8.0)

    def acquire_wait(self, n_bytes: int) -> float:
        """返回需等待秒数；0=立即可发（此时已扣减）。不足时不扣减。"""
        if n_bytes < 0:
            raise ValueError(f"n_bytes must be >= 0, got {n_bytes}")
        if n_bytes > self._capacity:
            raise ValueError(
                f"n_bytes {n_bytes} 超过桶容量 {self._capacity}，永远无法满足；请按 capacity 分块取令牌"
            )
        self._refill()
        if self._tokens >= n_bytes - _EPS:
            self._tokens = max(0.0, self._tokens - n_bytes)
            return 0.0
        if self._rate <= 0:
            return float("inf")  # 完全阻断档
        return (n_bytes - self._tokens) * 8.0 / self._rate

    def pending_s(self, n_bytes: int) -> float:
        """纯查询不改状态（探测/日志用）。"""
        if n_bytes < 0:
            raise ValueError(f"n_bytes must be >= 0, got {n_bytes}")
        if self._tokens >= n_bytes - _EPS:
            return 0.0
        if self._rate <= 0:
            return float("inf")
        return (n_bytes - self._tokens) * 8.0 / self._rate

    def refill_now(self) -> float:
        """当前 token 字节数（惰性补充后；测试与遥测用）。"""
        self._refill()
        return self._tokens
