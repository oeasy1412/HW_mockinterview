"""TelemetryClient 上报/断链补发、BacklogSampler 窗口聚合、HostStats 发射。"""

from __future__ import annotations

import asyncio
import json
import threading

import pytest
import websockets

from client.monitor import BacklogSampler, HostStats, TelemetryClient


class _StepClock:
    """可步进 ms 钟（BacklogSampler 注入）。"""

    def __init__(self) -> None:
        self.ms = 0.0

    def now_ms(self) -> float:
        return self.ms


async def _fake_server(port: int, received: list, ready: asyncio.Event, stop: asyncio.Event):
    async def handler(ws):
        ready.set()
        async for msg in ws:
            for line in str(msg).splitlines():
                if line.strip():
                    received.append(json.loads(line))
            if stop.is_set():
                return
    async with websockets.serve(handler, "127.0.0.1", port):
        ready.set()
        await stop.wait()


async def test_emit_five_events_received_single_lines() -> None:
    received: list = []
    ready, stop = asyncio.Event(), asyncio.Event()
    srv = asyncio.create_task(_fake_server(19301, received, ready, stop))
    await ready.wait()
    tc = TelemetryClient("ws://127.0.0.1:19301", side="client", session_id="s-1")
    runner = asyncio.create_task(tc.run())
    await asyncio.sleep(0.2)
    for i in range(5):
        tc.emit("net.rtt_ms", {"rtt_ctrl_ms": float(i)})
    await asyncio.sleep(0.4)
    stop.set()
    runner.cancel()
    await asyncio.gather(runner, srv, return_exceptions=True)
    assert len(received) == 5
    assert all(r["kind"] == "net.rtt_ms" for r in received)
    assert [r["seq"] for r in received] == [0, 1, 2, 3, 4]
    assert received[0]["session_id"] == "s-1"
    assert "\n" not in json.dumps(received[0])


async def test_disconnect_ring_replay_and_dropped() -> None:
    tc = TelemetryClient("ws://127.0.0.1:19399", side="client")  # 无服务 → 断链
    for i in range(600):
        tc.emit("host.cpu_pct", float(i))
    evs = tc._drain_outq()
    assert len(evs) == 600
    tc._to_ring(evs)  # run 断链路径同一逻辑
    assert len(tc._ring) == 512
    assert tc.dropped == 88
    assert tc._ring[0].seq == 88  # 最老 88 条被丢


def test_backlog_sampler_window_max() -> None:
    tc = TelemetryClient("ws://127.0.0.1:1")
    clock = _StepClock()
    frames = iter([(1, 10), (3, 300), (2, 50), (1, 1)])
    s = BacklogSampler(lambda: next(frames), tc, sample_ms=200, clock=clock, sleep=None)
    s._sample_once()  # t=0 窗开 (1,10)
    clock.ms = 100.0
    s._sample_once()  # (3,300)
    clock.ms = 300.0
    s._sample_once()  # (2,50)
    clock.ms = 1200.0
    s._sample_once()  # now-win>=1000 → emit + 归零
    evs = tc._drain_outq()
    assert [e.kind for e in evs] == ["ws.backlog_bytes"]
    assert evs[0].value == {"side": "client", "frames_max": 3, "bytes_max": 300}
    s._sample_once()  # 新窗未满不发射
    assert tc._drain_outq() == []


async def test_backlog_sampler_run_loop_integration() -> None:
    tc = TelemetryClient("ws://127.0.0.1:1")
    depths = iter([(5, 100)] * 1000)
    s = BacklogSampler(lambda: next(depths), tc, sample_ms=20, window_ms=60)
    stop = asyncio.Event()
    task = asyncio.create_task(s.run(stop=stop))
    await asyncio.sleep(0.2)
    stop.set()
    await task
    evs = tc._drain_outq()
    assert any(e.kind == "ws.backlog_bytes" and e.value["frames_max"] == 5 for e in evs)


def test_host_stats_emits_three_kinds() -> None:
    tc = TelemetryClient("ws://127.0.0.1:1")

    class _FakeIO:
        def __init__(self, sent: int, recv: int):
            self.bytes_sent = sent
            self.bytes_recv = recv

    class _FakePsutil:
        def __init__(self) -> None:
            self.n = 0

        def cpu_percent(self, interval=None):
            return 42.0

        def virtual_memory(self):
            return type("M", (), {"percent": 55.0})()

        def net_io_counters(self):
            self.n += 1
            return _FakeIO(1000 * self.n, 2000 * self.n)

    ps = _FakePsutil()
    clock = _StepClock()
    hs = HostStats(tc, period_s=0.01, psutil_mod=ps, clock=clock)
    hs.sample_once()  # 基准：记录 _last_io/_last_t
    ps.net_io_counters = lambda: _FakeIO(1000 + 1500, 2000 + 2500)  # 1s 内 +4000B
    clock.ms += 1000.0  # 模拟 1s 前采样（HostStats 时基 ms）
    hs.sample_once()
    evs = tc._drain_outq()
    kinds = sorted(e.kind for e in evs)
    assert kinds == ["host.cpu_pct", "host.cpu_pct", "host.mem_pct", "host.mem_pct",
                     "host.net_bps", "host.net_bps"]
    cpu_ev = next(e for e in evs if e.kind == "host.cpu_pct")
    assert cpu_ev.value == 42.0
    net_ev = [e for e in evs if e.kind == "host.net_bps"][-1]  # 第二次采样才有差分
    assert net_ev.value == pytest.approx(4000 * 8, rel=0.01)


def test_emit_thread_safety_and_seq_monotonic() -> None:
    tc = TelemetryClient("ws://127.0.0.1:1")

    def burst():
        for _ in range(200):
            tc.emit("host.cpu_pct", 1.0)

    threads = [threading.Thread(target=burst) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    evs = tc._drain_outq()
    seqs = sorted(e.seq for e in evs)
    assert seqs == list(range(800))


def test_hoststats_battery_present_emits_rounded() -> None:
    class _Bat:
        percent = 77.44

    class _Ps:
        def cpu_percent(self, interval=None):
            return 10.0

        def virtual_memory(self):
            return type("M", (), {"percent": 20.0})()

        def net_io_counters(self):
            return type("IO", (), {"bytes_sent": 0, "bytes_recv": 0})()

        def sensors_battery(self):
            return _Bat()

    tc = TelemetryClient("ws://127.0.0.1:1")
    HostStats(tc, psutil_mod=_Ps(), clock=_StepClock()).sample_once()
    bat = [e for e in tc._drain_outq() if e.kind == "host.battery_pct"]
    assert len(bat) == 1
    assert bat[0].value == 77.4  # round(percent, 1)


def test_hoststats_battery_missing_branches_silent() -> None:
    # 台式机常态两分支：sensors_battery 返回 None / 直接抛异常 → 均不发射
    class _PsNone:
        def cpu_percent(self, interval=None):
            return 10.0

        def virtual_memory(self):
            return type("M", (), {"percent": 20.0})()

        def net_io_counters(self):
            return type("IO", (), {"bytes_sent": 0, "bytes_recv": 0})()

        def sensors_battery(self):
            return None

    class _PsRaise(_PsNone):
        def sensors_battery(self):
            raise AttributeError("no sensors_battery on this platform")

    for ps in (_PsNone(), _PsRaise()):
        tc = TelemetryClient("ws://127.0.0.1:1")
        HostStats(tc, psutil_mod=ps, clock=_StepClock()).sample_once()
        assert all(e.kind != "host.battery_pct" for e in tc._drain_outq())
