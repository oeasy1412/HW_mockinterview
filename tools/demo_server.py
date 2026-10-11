"""控制台演示装配（验收③）：8000 静态页 + /api/snapshot + /healthz；9300/9301 假遥测流。

独立于兄弟 Gateway（联调前的最小自足装配）：
- :9301 = TelemetryHub 入向 + console 订阅扇出（telemetry_handler）
- :9300 = ControlWS（demo 假 client：FORCE_TIER 就地改状态 + 发决策/patch/ack 事件）
- :8000 = stdlib console（server/console_api，ThreadingHTTPServer）：console/ 静态 +
  /api/snapshot + /healthz（B2-13②：环境无 fastapi，原 "FastAPI" 口径已腐烂）

启动：D:/mockinterview/.venv/Scripts/python.exe -m tools.demo_server
（B2-13①：自 server/controlplane/ 挪出——D6/OQ2 禁止 server 包 import client，
tools/ 属中立地皮；下方 _tier_assignments 为 client/control/rule_shell 同款本地化，
真相源仍是 rule_shell，改动须两处同步。）
"""

from __future__ import annotations

import asyncio
import json
import random
import time

import websockets

from client.control.events import Thresholds
from common.schema.placement import Assignment
from common.telemetry import make_event
from common.util.clock import MonoClock
from server.console_api import start_console_http
from server.controlplane import ControlWS, BWProber
from server.telemetry_sink import TelemetryHub, telemetry_handler

_CLOCK = MonoClock()


def _pose_assignment(tier_key: str) -> Assignment:
    """tier_key ∈ {L0,L1,L2,L3} → §2.3 档位映射（rule_shell._pose_assignment 本地化）。"""
    if tier_key == "L0":
        return Assignment(side="server", tier="c2",
                          params={"fps": 15, "preset": "320x240"})
    if tier_key == "L1":
        return Assignment(side="server", tier="c1",
                          params={"fps": 15, "preset": "320x240"})
    if tier_key == "L2":
        return Assignment(side="client", tier="c1", params={"fps": 30})
    return Assignment(side="client", tier="c0", params={"fps": 30, "preset": "640x480"})


def _tier_assignments(tier_key: str) -> dict[str, Assignment]:
    """全局档 → 三支路 assignments（rule_shell.tier_assignments 本地化，解除
    server→client 包级依赖——tools/ import client 不违 D6，但决策目录单点仍在
    client/control/rule_shell）。"""
    return {
        "pose": _pose_assignment(tier_key),
        "asr": Assignment(side="client" if tier_key == "L3" else "server",
                          tier="zipformer-zh-14M-int8" if tier_key == "L3"
                          else "paraformer-large-int8"),
        "score": Assignment(side="client" if tier_key == "L3" else "server",
                            tier="rubric" if tier_key == "L3" else "laya-322M"),
    }

T0 = time.time()
_state = {
    "state": "STABLE", "tier": "L0", "epoch": 40,
    "assignments": {b: a.model_dump() for b, a in _tier_assignments("L0").items()},
    # B2-13③：阈值读 Thresholds()（client [control] 真相），不再硬编码副本
    "thresholds": Thresholds().model_dump(),
}


def snapshot_provider() -> dict:
    return {
        "ts_ms": time.time() * 1000, "state": _state["state"], "tier": _state["tier"],
        "epoch": _state["epoch"], "assignments": _state["assignments"],
        "client_connected": True, "thresholds": _state["thresholds"],
        "uptime_s": round(time.time() - T0, 1),
        "reason": "EV_PERIODIC", "rtt_ms": 28.0,
        "bw": {"ewma_mbps": 9.8, "burst_mbps": 11.2, "passive_mbps": 9.1, "fresh": True},
    }


def _fake_event(hub: TelemetryHub, seq_box: list, side: str, kind: str, value: dict) -> None:
    seq_box[0] += 1
    hub.inject(make_event(side, kind, value, seq=seq_box[0], session_id="demo",
                          clock=_CLOCK))


async def fake_telemetry(hub: TelemetryHub, prober: BWProber) -> None:
    seq = [0]
    bw = 9.8
    while True:
        bw = max(0.2, min(24.0, bw + random.uniform(-1.2, 1.2)))
        _fake_event(hub, seq, "server", "net.bw_probe",
                    {"burst_mbps": round(bw * 1.15, 2), "ewma_mbps": round(bw, 2),
                     "passive_mbps": round(bw * 0.93, 2), "fresh": True})
        prober._ewma = bw
        _fake_event(hub, seq, "server", "net.rtt_ms",
                    {"rtt_ctrl_ms": round(random.uniform(18, 40), 1),
                     "rtt_data_ms": round(random.uniform(22, 48), 1),
                     "ewma_ms": 30.0, "miss_streak": 0})
        _fake_event(hub, seq, "client", "ws.backlog_bytes",
                    {"side": "client", "frames_max": random.choice([0, 0, 1, 2]),
                     "bytes_max": random.choice([0, 12000, 48000])})
        _fake_event(hub, seq, "client", "pose.fps",
                    {"fps": round(random.uniform(27, 30.5), 1), "ewma_fps": 29.0})
        _fake_event(hub, seq, "server", "asr.rtf",
                    {"rtf_last": round(random.uniform(0.25, 0.45), 3),
                     "rtf_ewma": 0.34, "p95": 0.5})
        _fake_event(hub, seq, "server", "score.infer_ms",
                    {"infer_ms": round(random.uniform(90, 180), 1), "side": "server"})
        _fake_event(hub, seq, "server", "host.cpu_pct", round(random.uniform(20, 45), 1))
        await asyncio.sleep(1.0)


async def demo_console_commands(ctrl: ControlWS, hub: TelemetryHub) -> None:
    """:9300 relay 的 demo 假 client：FORCE_TIER/INJECT 就地生效并回 resp + 决策事件流。"""
    seq = [5000]

    def ev(kind: str, value: dict) -> None:
        seq[0] += 1
        hub.inject(make_event("client", kind, value, seq=seq[0], session_id="demo",
                              clock=_CLOCK))
    while True:
        await asyncio.sleep(0.2)
        msg = getattr(ctrl, "_demo_queue", None)
        if not msg:
            continue
        ctrl._demo_queue = None
        cmd, rid, payload = msg
        if cmd == "FORCE_TIER":
            tier = payload.get("tier", "L0")
            old = _state["tier"]
            ev("fault.decider_event", {"event": "FORCE_TIER", "tier": tier})
            ev("fault.decider_state", {"from": "STABLE", "to": "EVALUATING", "reason": "EV_FORCE"})
            ev("fault.decider_state", {"from": "EVALUATING", "to": "SWITCHING", "reason": "EV_FORCE"})
            applied = random.randint(120, 400)
            _state["tier"] = tier
            _state["epoch"] += 1
            _state["assignments"] = {b: a.model_dump() for b, a in tier_assignments(tier).items()}
            _state["state"] = "COOLDOWN"
            ev("fault.decider_state", {"from": "SWITCHING", "to": "COOLDOWN", "reason": "EV_FORCE"})
            ev("placement.changed", {"ok": True, "epoch": _state["epoch"],
                                     "applied_ms": applied, "reason": "EV_FORCE",
                                     "detail": {"pose": "crossfaded", "asr": "resubscribed",
                                                "score": "sentence-boundary"}})
            ctrl.note_client_state(_state)
            await ctrl._fanout_consoles({"resp": "ok", "req_id": rid,
                                         "epoch": _state["epoch"],
                                         "payload": {"ok": True, "applied_ms": applied}})
            ev("fault.exec_ack", {"req_id": rid, "epoch": _state["epoch"], "applied_ms": applied})
            await asyncio.sleep(1.0)
            _state["state"] = "STABLE"
            ev("fault.decider_state", {"from": "COOLDOWN", "to": "STABLE", "reason": "EV_FORCE"})
            ctrl.note_client_state(_state)
        elif cmd == "INJECT_WEAK_NET":
            ev("fault.cmd_received", {"cmd": "INJECT_WEAK_NET", **payload})
            bw = payload.get("rate_mbps", 0.0)
            prober._ewma = bw if bw > 0 else 12.0
            await ctrl._fanout_consoles({"resp": "ok", "req_id": rid,
                                         "payload": {"ok": True, "rate_mbps": bw}})


async def main() -> None:
    hub = TelemetryHub()
    prober = BWProber()
    ctrl = ControlWS()
    ctrl.attach_hub(hub)
    ctrl.attach_probe(prober)
    ctrl.note_client_state(dict(_state))  # demo：预置 L0 状态（真实装配由 client hello/state 推送）

    class _StubClient:  # demo：client_connected=True 的哑客户端（ping/relay 由 demo 接管）
        def try_send(self, obj):
            pass
        async def try_send_await(self, obj):
            pass

    ctrl._client = _StubClient()

    original_relay = ctrl.relay_to_client

    def relay(msg: dict) -> bool:  # demo：无真 client → 就地入队
        if msg.get("cmd") in ("FORCE_TIER", "INJECT_WEAK_NET", "SET_PLACEMENT"):
            ctrl._demo_queue = (msg["cmd"], msg.get("req_id"), msg.get("payload", {}))
            return True
        return original_relay(msg)

    ctrl.relay_to_client = relay  # demo 装配缝

    async def handler_9301(ws):
        await telemetry_handler(hub)(ws)

    async def intake_9301(ws):  # 双向：入向发布（demo 无真 client，仅 console 订阅）
        handler = telemetry_handler(hub)
        await handler(ws)

    tel_srv = await websockets.serve(intake_9301, "127.0.0.1", 9301)
    ctrl_srv = await websockets.serve(ctrl.handler, "127.0.0.1", 9300)
    asyncio.create_task(ctrl.ping_loop())
    asyncio.create_task(ctrl.snapshot_loop())
    asyncio.create_task(fake_telemetry(hub, prober))
    asyncio.create_task(demo_console_commands(ctrl, hub))

    def healthz():
        s = snapshot_provider()
        return {"status": "ok", "uptime_s": s["uptime_s"], "epoch": s["epoch"],
                "tier": s["tier"], "state": s["state"], "client_connected": True}

    http_srv = start_console_http(snapshot_provider, healthz_fn=healthz, port=8000)
    print("demo console: http://127.0.0.1:8000/  (9300/9301 fake streams running)")
    try:
        await asyncio.Event().wait()
    finally:
        from server.console_api import stop_console_http
        stop_console_http(http_srv)
        tel_srv.close()
        ctrl_srv.close()


if __name__ == "__main__":
    asyncio.run(main())
