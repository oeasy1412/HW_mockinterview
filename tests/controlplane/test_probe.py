"""T5 单测：BWProber burst 速率/EWMA/新鲜度、ProbeSender 自适应帧数与回声 RTT。"""

from __future__ import annotations

import asyncio

import pytest

from client.monitor import TelemetryClient
from client.monitor.probe_sender import ProbeConfig, ProbeSender
from server.controlplane import BWProber


def _feed_burst(prober: BWProber, pid: int, n_frames: int, payload_len: int,
                t0_ms: float, step_ms: float) -> float:
    t = t0_ms
    for i in range(n_frames):
        prober._on_frame({"probe_id": pid, "idx": i, "of": n_frames}, b"x" * payload_len, t)
        t += step_ms
    return t


def test_burst_rate_100kb_10ms() -> None:
    p = BWProber()
    _feed_burst(p, pid=1, n_frames=6, payload_len=16667, t0_ms=1000.0, step_ms=2.0)
    p._close_burst()  # ~100KB / ~10ms
    snap = p.snapshot()
    assert snap["burst_mbps"] == pytest.approx(80.0, rel=0.1)
    assert snap["ewma_mbps"] == pytest.approx(80.0, rel=0.1)  # 首样本播种
    assert snap["fresh"] is True


def test_short_burst_discarded() -> None:
    p = BWProber()
    _feed_burst(p, pid=1, n_frames=4, payload_len=4096, t0_ms=1000.0, step_ms=1.0)  # 3ms
    p._close_burst()
    snap = p.snapshot()
    assert snap["burst_mbps"] is None and snap["ewma_mbps"] is None


def test_ewma_alpha_manual() -> None:
    p = BWProber(alpha=0.3)
    _feed_burst(p, 1, 6, 16667, 1000.0, 2.0)  # ≈80 Mbps
    p._close_burst()
    _feed_burst(p, 2, 6, 4167, 3000.0, 2.0)  # ≈20 Mbps（100KB/40ms）
    p._close_burst()
    assert p.snapshot()["ewma_mbps"] == pytest.approx(0.3 * 20 + 0.7 * 80, rel=0.05)


def test_adaptive_frames_by_bw_est() -> None:
    link = type("L", (), {"on_probe_echo": None,
                          "send_probe": staticmethod(lambda *a: True)})()
    tc = TelemetryClient("ws://127.0.0.1:1")
    s = ProbeSender(link, tc)
    s.bw_est_mbps = 0.5
    assert s.burst_frames() == 1  # 0.5M×0.1s/8 = 6.25KB → clamp 16KB → 1 帧
    s.bw_est_mbps = 10.0
    assert s.burst_frames() == 8  # 125KB → 125K/16K = 7.6 → round 8
    s.bw_est_mbps = 100.0
    assert s.burst_frames() == 8  # 上限 128KB


def test_freshness_window() -> None:
    p = BWProber()
    _feed_burst(p, 1, 6, 16667, 1000.0, 2.0)
    p._close_burst()
    assert p.snapshot()["fresh"] is True
    p._last_burst_mono -= 6.0  # 模拟 >5s 前
    snap = p.snapshot()
    assert snap["fresh"] is False
    assert snap["ewma_mbps"] is not None  # 数值保留，消费方回退 passive


def test_passive_media_bytes_differential() -> None:
    p = BWProber()
    p.note_media_bytes(50_000, rx_mono_ms=0.0)  # 首样本只定窗起点
    p.note_media_bytes(100_000, rx_mono_ms=1000.0)  # 1s 窗内交付 100KB → 0.8 Mbps
    assert p.snapshot()["passive_mbps"] == pytest.approx(0.8, rel=0.01)
    p.note_media_bytes(50_000, rx_mono_ms=2000.0)  # 新窗只计新样本 → 0.4 Mbps
    assert p.snapshot()["passive_mbps"] == pytest.approx(0.4, rel=0.01)
def test_probe_sender_echo_min_rtt() -> None:
    link = type("L", (), {"on_probe_echo": None,
                          "send_probe": staticmethod(lambda *a: True)})()
    tc = TelemetryClient("ws://127.0.0.1:1")

    class _C:
        def now_ms(self):
            return 100.0

    s = ProbeSender(link, tc, clock=_C())
    s.bw_est_mbps = 10.0
    s._burst_once()  # probe_id=1, 8 帧, send_ts=100
    # 回声乱序到达：RTT 取 burst 内最小
    s._on_echo(1, 3, 8, b"", rx_mono_ms=150.0)  # 50ms
    s._on_echo(1, 0, 8, b"", rx_mono_ms=120.0)  # 20ms ← min
    s._on_echo(1, 7, 8, b"", rx_mono_ms=200.0)  # 末帧 → finalize
    evs = tc._drain_outq()
    assert [e.kind for e in evs] == ["net.rtt_ms"]
    assert evs[0].value["rtt_data_ms"] == pytest.approx(20.0)


def test_probe_sender_run_loop_sends() -> None:
    sent: list = []

    class L:
        on_probe_echo = None

        def send_probe(self, pid, idx, of, payload):
            sent.append((pid, idx, of))
            return True

    tc = TelemetryClient("ws://127.0.0.1:1")
    s = ProbeSender(L(), tc, ProbeConfig(period_s=0.05))
    s.bw_est_mbps = 10.0

    async def go():
        stop = asyncio.Event()
        task = asyncio.create_task(s.run(stop=stop))
        await asyncio.sleep(0.18)
        stop.set()
        await task

    asyncio.run(go())
    assert len(sent) >= 8  # 至少一个完整 burst（bw=10 → 8 帧）
    per_pid: dict = {}
    for pid, idx, of in sent:
        per_pid.setdefault(pid, set()).add(idx)
    assert all(len(idxs) == 8 for idxs in per_pid.values())  # 每个 pid 恰好整 burst
