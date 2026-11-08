"""控制面 WS 单测：HeartbeatTracker 配对、ControlWS client/console 双角色、命令中继、快照推送。"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
import websockets

from common.telemetry import make_event
from common.util.clock import MonoClock
from server.controlplane import ControlWS, HeartbeatTracker
from server.telemetry_sink import TelemetryHub

PORT = 19600


class _Clock:
    def __init__(self) -> None:
        self.ms = 10_000.0

    def now_ms(self) -> float:
        return self.ms

    def wall_ms(self) -> float:
        return 1.7e12 + self.ms


def test_tracker_pairs_ping_pong() -> None:
    t = HeartbeatTracker()
    t.on_ping_sent(1, ts_ms=1000.0)
    rtt = t.on_pong(1, ts_ms=1000.0, now_ms=1030.0)
    assert rtt == pytest.approx(30.0)
    assert t.miss_streak == 0
    t.on_ping_sent(2, ts_ms=2000.0)
    assert t.on_pong(2, ts_ms=2000.0, now_ms=3500.0) is None  # >1s → miss 不入 EWMA
    assert t.miss_streak == 1
    t.on_ping_sent(3, ts_ms=3000.0)
    t.on_pong_miss()
    assert t.miss_streak == 2
    assert t.on_pong(99, 0, 0) is None  # 未知 seq 不崩


async def _serve(ctrl: ControlWS, port: int = PORT):
    server = await websockets.serve(ctrl.handler, "127.0.0.1", port)
    return server


async def test_client_hello_ping_pong_cycle() -> None:
    ctrl = ControlWS(clock=_Clock())
    hub = TelemetryHub()
    ctrl.attach_hub(hub)
    server = await _serve(ctrl)
    pinger = asyncio.create_task(ctrl.ping_loop())
    async with websockets.connect(f"ws://127.0.0.1:{PORT}") as ws:
        await ws.send(json.dumps({"t": "hello", "session_id": "s-1", "epoch": 5,
                                  "tier": "L1", "reason": "EV_MANUAL"}))
        ack = json.loads(await asyncio.wait_for(ws.recv(), 2))
        assert ack == {"t": "hello_ack", "epoch": 5}
        # 周期 ping 到达 → 回 pong → tracker 记 RTT
        raw = await asyncio.wait_for(ws.recv(), 3)
        ping = json.loads(raw)
        assert ping["t"] == "ping" and "seq" in ping and "ts" in ping
        await ws.send(json.dumps({"t": "pong", "seq": ping["seq"], "ts": ping["ts"]}))
        await asyncio.sleep(0.1)
        assert ctrl.tracker.last_rtt_ms is not None
        assert ctrl.client_connected
        # hub 收到 server 侧 rtt_ctrl 遥测
        assert "net.rtt_ms" in hub.latest
        # client 也可主动 ping server → 回显 pong
        await ws.send(json.dumps({"t": "ping", "seq": 77, "ts": 42.0}))
        pong = json.loads(await asyncio.wait_for(ws.recv(), 2))
        # 回显语义已废——pong 携 server 单调钟（注入 _Clock 值）
        assert pong["t"] == "pong" and pong["seq"] == 77
        assert pong["ts"] == pytest.approx(10_000.0)
    await asyncio.sleep(0.1)
    assert not ctrl.client_connected
    pinger.cancel()
    server.close()
    await server.wait_closed()


async def test_console_force_tier_relayed_to_client() -> None:
    ctrl = ControlWS(clock=_Clock())
    hub = TelemetryHub()
    ctrl.attach_hub(hub)
    server = await _serve(ctrl, PORT + 1)
    relayed: list = []
    async with websockets.connect(f"ws://127.0.0.1:{PORT + 1}") as client_ws:
        # 假 client：连入后把一切命令转发给 relayed 列表
        async def fake_client():
            async with websockets.connect(f"ws://127.0.0.1:{PORT + 1}") as cws:
                await cws.send(json.dumps({"t": "hello", "session_id": "fc", "epoch": 9}))
                async for m in cws:
                    relayed.append(json.loads(m))
        ft = asyncio.create_task(fake_client())
        await asyncio.sleep(0.15)
        async with websockets.connect(f"ws://127.0.0.1:{PORT + 1}") as console_ws:
            await console_ws.send(json.dumps({"t": "role", "role": "console", "session": "web-1"}))
            snap = json.loads(await asyncio.wait_for(console_ws.recv(), 2))
            assert snap["push"] == "snapshot"
            assert set(snap["payload"]) >= {"ts_ms", "state", "tier", "epoch", "assignments",
                                            "client_connected", "thresholds", "uptime_s"}
            assert snap["payload"]["client_connected"] is True
            await console_ws.send(json.dumps({
                "cmd": "FORCE_TIER", "req_id": "c1", "payload": {"tier": "L2", "ttl_s": 0}}))
            resp = json.loads(await asyncio.wait_for(console_ws.recv(), 2))
            assert resp == {"resp": "ok", "req_id": "c1", "payload": {"relayed": True}}
            await asyncio.sleep(0.15)
            assert any(m.get("cmd") == "FORCE_TIER" and m.get("req_id") == "c1"
                       for m in relayed)
            # NEXT_QUESTION 同走中继（题库轮换）
            await console_ws.send(json.dumps({"cmd": "NEXT_QUESTION", "req_id": "c2",
                                              "payload": {}}))
            resp = json.loads(await asyncio.wait_for(console_ws.recv(), 2))
            assert resp == {"resp": "ok", "req_id": "c2", "payload": {"relayed": True}}
            await asyncio.sleep(0.15)
            assert any(m.get("cmd") == "NEXT_QUESTION" and m.get("req_id") == "c2"
                       for m in relayed)
            # 未知命令 → nack unknown_cmd
            await console_ws.send(json.dumps({"cmd": "NOPE", "req_id": "c9"}))
            # 跳过期间可能的 snapshot 推送
            for _ in range(4):
                msg = json.loads(await asyncio.wait_for(console_ws.recv(), 2))
                if msg.get("resp"):
                    break
            assert msg["resp"] == "nack" and msg["payload"]["err"] == "unknown_cmd"
        ft.cancel()
    pinger = None
    server.close()
    await server.wait_closed()


async def test_client_offline_nack_and_ack_forward() -> None:
    ctrl = ControlWS(clock=_Clock())
    hub = TelemetryHub()
    ctrl.attach_hub(hub)
    server = await _serve(ctrl, PORT + 2)
    async with websockets.connect(f"ws://127.0.0.1:{PORT + 2}") as console_ws:
        await console_ws.send(json.dumps({"t": "role", "role": "console"}))
        await console_ws.recv()  # 首帧 snapshot
        await console_ws.send(json.dumps({
            "cmd": "SET_PLACEMENT", "req_id": "c3",
            "payload": {"patch": {}, "reason": "EV_MANUAL"}}))
        resp = json.loads(await asyncio.wait_for(console_ws.recv(), 2))
        assert resp["resp"] == "nack" and resp["payload"]["err"] == "client_offline"
    server.close()
    await server.wait_closed()


async def test_client_ack_forwarded_to_console_and_hub() -> None:
    ctrl = ControlWS(clock=_Clock())
    hub = TelemetryHub()
    ctrl.attach_hub(hub)
    server = await _serve(ctrl, PORT + 3)
    got: dict = {}

    async def console_session():
        async with websockets.connect(f"ws://127.0.0.1:{PORT + 3}") as ws:
            await ws.send(json.dumps({"t": "role", "role": "console"}))
            while True:
                m = json.loads(await ws.recv())
                if m.get("resp"):
                    got.update(m)
                    return

    cons = asyncio.create_task(console_session())
    await asyncio.sleep(0.15)
    async with websockets.connect(f"ws://127.0.0.1:{PORT + 3}") as client_ws:
        await client_ws.send(json.dumps({"t": "hello", "session_id": "c", "epoch": 3}))
        await asyncio.sleep(0.05)
        await client_ws.send(json.dumps({
            "resp": "ack", "req_id": "c1",
            "payload": {"ok": True, "epoch": 4, "applied_ms": 210.0,
                        "detail": {"pose": "crossfaded"}}}))
        # client state 推送 → 快照采纳
        await client_ws.send(json.dumps({
            "t": "state", "payload": {"state": "COOLDOWN", "tier": "L2", "epoch": 4,
                                      "assignments": {}, "thresholds": {"bw_l1_down": 1.2}}}))
        await asyncio.sleep(0.3)
    await asyncio.wait_for(cons, 3)
    assert got["resp"] == "ack" and got["payload"]["applied_ms"] == 210.0
    assert "fault.exec_ack" in hub.latest
    assert ctrl.build_snapshot()["state"] == "COOLDOWN"
    assert ctrl.build_snapshot()["thresholds"] == {"bw_l1_down": 1.2}
    server.close()
    await server.wait_closed()


async def test_begin_end_run_routed_to_sink() -> None:
    ctrl = ControlWS(clock=_Clock())
    calls: list = []
    ctrl.attach_sink_rotate(lambda action, run_id, meta: calls.append((action, run_id, meta)))
    server = await _serve(ctrl, PORT + 4)
    async with websockets.connect(f"ws://127.0.0.1:{PORT + 4}") as console_ws:
        await console_ws.send(json.dumps({"t": "role", "role": "console"}))
        await console_ws.recv()
        # 包络形
        await console_ws.send(json.dumps({
            "cmd": "BEGIN_RUN", "req_id": "e1",
            "payload": {"run_id": "run-x", "label": "L1"}}))
        r1 = json.loads(await asyncio.wait_for(console_ws.recv(), 2))
        # 平铺形
        await console_ws.send(json.dumps({"cmd": "END_RUN", "req_id": "e2", "run_id": "run-x"}))
        r2 = None
        for _ in range(3):
            m = json.loads(await asyncio.wait_for(console_ws.recv(), 2))
            if m.get("resp"):
                r2 = m
                break
        assert r1 == {"resp": "ok", "req_id": "e1", "payload": {"run_id": "run-x"}}
        assert r2["resp"] == "ok" and r2["payload"]["run_id"] == "run-x"
    assert calls == [("BEGIN_RUN", "run-x", {"label": "L1"}), ("END_RUN", "run-x", None)]
    server.close()
    await server.wait_closed()


async def test_snapshot_push_on_state_change_and_missing_streak() -> None:
    ctrl = ControlWS(clock=_Clock())
    hub = TelemetryHub()
    ctrl.attach_hub(hub)
    probe = type("P", (), {"snapshot": staticmethod(lambda: {"ewma_mbps": 2.0, "fresh": True})})()
    ctrl.attach_probe(probe)
    server = await _serve(ctrl, PORT + 5)
    snaps: list = []
    looper = asyncio.create_task(ctrl.snapshot_loop())

    async def console_session():
        async with websockets.connect(f"ws://127.0.0.1:{PORT + 5}") as ws:
            await ws.send(json.dumps({"t": "role", "role": "console"}))
            while not any(s.get("state") == "STABLE" for s in snaps):
                m = json.loads(await ws.recv())
                if m.get("push") == "snapshot":
                    snaps.append(m["payload"])

    cons = asyncio.create_task(console_session())
    await asyncio.sleep(0.15)
    async with websockets.connect(f"ws://127.0.0.1:{PORT + 5}") as client_ws:
        await client_ws.send(json.dumps({"t": "hello", "session_id": "c", "epoch": 1}))
        await asyncio.sleep(0.1)
        await client_ws.send(json.dumps({
            "t": "state", "payload": {"state": "STABLE", "tier": "L0", "epoch": 1,
                                      "assignments": {"pose": {"side": "server"}}}}))
        await asyncio.wait_for(cons, 3)
    stable = next(s for s in snaps if s["state"] == "STABLE")
    assert stable["bw"] == {"ewma_mbps": 2.0, "fresh": True}
    assert stable["signals"] == hub.latest
    assert stable["client_connected"] is True
    assert stable["assignments"] == {"pose": {"side": "server"}}
    # miss 累计
    for _ in range(3):
        ctrl.tracker.on_pong_miss()
    assert ctrl.build_snapshot()["miss_streak"] == 3
    looper.cancel()
    server.close()
    await server.wait_closed()


class _StubClient:
    """无真 WS 的 client 替身：记录 try_send 载荷（ping_loop 行为验证用）。"""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def try_send(self, obj: dict) -> None:
        self.sent.append(obj)


async def test_ping_loop_reaps_stale_pings_and_counts_miss() -> None:
    """接线验收：ping_loop 每拍清超龄 pending → on_pong_miss 生效，
    build_snapshot miss_streak 真实增长（此前 on_pong_miss 只有测试直调）。"""
    clock = _Clock()
    ctrl = ControlWS(clock=clock)
    stub = _StubClient()
    ctrl._client = stub
    task = asyncio.create_task(ctrl.ping_loop())
    try:
        # 事件等待替代固定 sleep：容忍 1s 节拍在高负载下迟到，避免偶红
        async def _wait_until(pred, timeout=5.0):
            deadline = asyncio.get_running_loop().time() + timeout
            while not pred():
                assert asyncio.get_running_loop().time() < deadline, "等待 ping_loop 超时"
                await asyncio.sleep(0.02)

        pings = lambda: [m.get("seq") for m in stub.sent if m.get("t") == "ping"]
        await _wait_until(lambda: pings() == [1])  # beat 1：发 ping seq=1
        assert ctrl.tracker.miss_streak == 0
        clock.ms += 3500  # seq=1 无 pong 超龄（>3s 阈值）
        await _wait_until(lambda: ctrl.tracker.miss_streak == 1)  # beat 2：reap → miss++
        await _wait_until(lambda: pings() == [1, 2])  # 随后发 ping seq=2
        assert ctrl.build_snapshot()["miss_streak"] == 1
        assert ctrl.tracker._pending == {2: clock.ms}  # 过期项已清（无界增长顺治）
    finally:
        task.cancel()


async def test_bad_placement_injects_exec_fail_and_logs(caplog) -> None:
    """验收：坏 placement（必败 sink）→ hub 出现 exec.fail（带异常摘要）
    且 caplog 有 exception 记录——不再静默无操作。"""
    ctrl = ControlWS(clock=_Clock())
    hub = TelemetryHub()
    ctrl.attach_hub(hub)

    def boom(payload: dict) -> None:
        raise ValueError("bad placement payload")

    ctrl.attach_placement_sink(boom)
    with caplog.at_level(logging.ERROR, logger="controlplane.control_ws"):
        await ctrl._on_client_msg(object(), {"t": "placement",
                                             "payload": {"epoch": 9, "tier": "L1"}})
        await asyncio.sleep(0.05)  # create_task(_maybe_await) 执行
    fail = hub.latest.get("fault.exec_fail")
    assert fail is not None, f"exec.fail missing from hub: {sorted(hub.latest)}"
    assert fail["phase"] == "placement_apply"
    assert fail["epoch"] == 9
    assert "ValueError: bad placement payload" in fail["error"]
    assert any(r.levelno >= logging.ERROR and "placement apply failed" in r.message
               and r.exc_info is not None for r in caplog.records)
