"""ProbeSender — client :9000 主动探测发送器（§3 信号2 上行半区）。

每 period_s：n = clamp(bw_est×0.1s/8, 16KB, 128KB)/16KB（round，≥1）帧逐帧
link.send_probe；on_probe_echo 按 probe_id 聚 burst，取最小 send→echo RTT
（抗排队膨胀，D2 双源之数据面源）→ 经 reporter 发 net.rtt_ms {rtt_data_ms}。
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

from common.util.clock import MonoClock
from .reporter import TelemetryClient


@dataclass
class ProbeConfig:
    period_s: float = 2.0
    min_burst_bytes: int = 16384
    max_burst_bytes: int = 131072
    target_duration_ms: float = 100.0
    chunk: int = 16384  # 16KB 步进


class ProbeSender:
    def __init__(self, link: Any, reporter: TelemetryClient, cfg: ProbeConfig | None = None, *,
                 clock: MonoClock | None = None,
                 sleep: Callable[[float], Any] = asyncio.sleep) -> None:
        self._link = link
        self._reporter = reporter
        self._cfg = cfg or ProbeConfig()
        self._clock = clock or MonoClock()
        self._sleep = sleep
        self._bw_est_mbps = 1.0
        self._probe_seq = 0
        self._open: dict[int, dict] = {}  # probe_id → {send_ts_ms, min_rtt, of}
        link.on_probe_echo = self._on_echo

    @property
    def bw_est_mbps(self) -> float:
        return self._bw_est_mbps

    @bw_est_mbps.setter
    def bw_est_mbps(self, v: float) -> None:
        self._bw_est_mbps = max(0.05, float(v))

    def burst_frames(self) -> int:
        """自适应帧数：clamp(bw_est×0.1/8, 16KB, 128KB)/chunk，round 后 ≥1（D3）。"""
        bytes_target = self._bw_est_mbps * 1e6 * (self._cfg.target_duration_ms / 1000.0) / 8.0
        clamped = max(self._cfg.min_burst_bytes, min(self._cfg.max_burst_bytes, bytes_target))
        return max(1, round(clamped / self._cfg.chunk))

    async def run(self, *, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        while not stop.is_set():
            self._burst_once()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._cfg.period_s)
            except asyncio.TimeoutError:
                pass

    def _burst_once(self) -> None:
        n = self.burst_frames()
        self._probe_seq += 1
        pid = self._probe_seq
        send_ts = self._clock.now_ms()
        self._open[pid] = {"send_ts_ms": send_ts, "min_rtt": None, "of": n}
        payload = os.urandom(self._cfg.chunk)
        for i in range(n):
            self._link.send_probe(pid, i, n, payload)  # False=令牌桶/策略丢弃，不重试
        # 超时回收：>10s 未完成的 burst
        stale = [p for p, b in self._open.items()
                 if self._clock.now_ms() - b["send_ts_ms"] > 10_000]
        for p in stale:
            self._finalize(p)

    def _on_echo(self, probe_id: int, idx: int, of: int, payload: bytes, rx_mono_ms: float) -> None:
        """link.on_probe_echo 回调（ImplDataPlane 契约签名）。"""
        b = self._open.get(int(probe_id))
        if b is None:
            return
        rtt = rx_mono_ms - b["send_ts_ms"]
        if b["min_rtt"] is None or rtt < b["min_rtt"]:
            b["min_rtt"] = rtt  # burst 内最小帧 RTT，抗排队膨胀
        if idx + 1 >= of or len(self._open) > 4:
            self._finalize(int(probe_id))

    def _finalize(self, probe_id: int) -> None:
        b = self._open.pop(probe_id, None)
        if b is None or b["min_rtt"] is None:
            return
        self._reporter.emit("net.rtt_ms", {
            "rtt_ctrl_ms": None, "rtt_data_ms": round(b["min_rtt"], 3),
        })
