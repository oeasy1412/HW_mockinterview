"""BWProber — 数据面探测 server 半部：0x50 PROBE_UP 帧计接收速率（§3 信号2）。

burst 判定：同 probe_id 的连续帧或 >200ms 空闲开启新 burst；
burst_mbps = Σpayload×8 / (t_last_rx − t_first_rx)；时长 <5ms 丢弃（D3/§3）。
EWMA α=0.3；被动兜底 = 网关媒体字节交付速率差分（note_media_bytes）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from common.util.clock import MonoClock, ewma

BURST_IDLE_MS = 200.0
MIN_BURST_MS = 5.0
FRESH_S = 5.0
PASSIVE_WINDOW_S = 1.0


@dataclass
class _Burst:
    probe_id: int
    t_first: float
    t_last: float
    total_bytes: int = 0
    frames: int = 0


class BWProber:
    def __init__(self, alpha: float = 0.3, *, clock: MonoClock | None = None) -> None:
        self._alpha = alpha
        self._clock = clock or MonoClock()
        self._ewma: float | None = None
        self._last_burst_mono: float | None = None
        self._cur: _Burst | None = None
        self._passive_bytes = 0
        self._passive_t0: float | None = None
        self._passive_mbps = 0.0
        self.burst_mbps: float | None = None

    def register(self, session: Any) -> None:
        """Gateway DataSession 挂载：cb(meta, payload: bytes, rx_mono_ms)（兄弟计划契约）。"""
        session.register_handler(0x50, self._on_frame)

    def _on_frame(self, meta: dict, payload: bytes, rx_mono_ms: float) -> None:
        pid = int(meta.get("probe_id", -1))
        now = rx_mono_ms
        cur = self._cur
        if cur is None or cur.probe_id != pid or now - cur.t_last > BURST_IDLE_MS:
            self._close_burst()
            cur = _Burst(probe_id=pid, t_first=now, t_last=now)
            self._cur = cur
        cur.t_last = now
        cur.total_bytes += len(payload)
        cur.frames += 1
        self._last_burst_mono = time.monotonic()

    def _close_burst(self) -> None:
        cur, self._cur = self._cur, None
        if cur is None:
            return
        dur_ms = cur.t_last - cur.t_first
        if dur_ms < MIN_BURST_MS or cur.total_bytes <= 0:
            return  # 时长 <5ms 的 burst 丢弃
        mbps = cur.total_bytes * 8.0 / (dur_ms / 1000.0) / 1e6
        self.burst_mbps = mbps
        self._ewma = ewma(self._ewma, mbps, self._alpha)

    def note_media_bytes(self, n: int, rx_mono_ms: float) -> None:
        """被动兜底：非 probe 媒体字节交付速率差分（1s 窗；首个样本只定窗起点）。"""
        if self._passive_t0 is None:
            self._passive_t0 = rx_mono_ms
            self._passive_bytes = 0
            return
        self._passive_bytes += n
        dt_ms = rx_mono_ms - self._passive_t0
        if dt_ms >= PASSIVE_WINDOW_S * 1000.0:
            self._passive_mbps = self._passive_bytes * 8.0 / (dt_ms / 1000.0) / 1e6
            self._passive_t0, self._passive_bytes = rx_mono_ms, 0

    def snapshot(self) -> dict:
        fresh = (self._last_burst_mono is not None
                 and time.monotonic() - self._last_burst_mono <= FRESH_S)
        return {
            "burst_mbps": round(self.burst_mbps, 3) if self.burst_mbps is not None else None,
            "ewma_mbps": round(self._ewma, 3) if self._ewma is not None else None,
            "passive_mbps": round(self._passive_mbps, 3),
            "fresh": fresh,
        }
