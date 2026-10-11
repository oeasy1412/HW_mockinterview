""":9300 命令表（console/实验 runner → server）。

三类处置：
- RELAY_CMDS（FORCE_TIER/SET_PLACEMENT/INJECT_WEAK_NET）→ 原样中继 client（D1：
  决策器/执行器在 client），回 {"resp":"ok","req_id"} 表示已中继；
- BEGIN_RUN/END_RUN → server 本地 sink 轮转（telemetry.jsonl 目录切分）；
- 未知 → nack{err:"unknown_cmd"}。

兼容两种线形：包络 {"cmd","req_id","payload":{...}} 与平铺 {"cmd","run_id","label"}。
"""

from __future__ import annotations

from typing import Any

RELAY_CMDS = frozenset({"FORCE_TIER", "SET_PLACEMENT", "INJECT_WEAK_NET"})
RUN_CMDS = frozenset({"BEGIN_RUN", "END_RUN"})


def _req_id(msg: dict) -> str | None:
    return msg.get("req_id")


def _payload(msg: dict) -> dict:
    """payload 取值：包络形取 payload；平铺形把其余键当 payload。"""
    if isinstance(msg.get("payload"), dict):
        return msg["payload"]
    return {k: v for k, v in msg.items() if k not in ("cmd", "req_id", "t", "role", "session")}


def _ok(req_id: str | None, payload: dict | None = None) -> dict:
    out: dict[str, Any] = {"resp": "ok", "req_id": req_id}
    if payload is not None:
        out["payload"] = payload
    return out


def _nack(req_id: str | None, err: str, **extra: Any) -> dict:
    return {"resp": "nack", "req_id": req_id, "payload": {"err": err, **extra}}


async def console_command(msg: dict, ctrl) -> dict:
    """ControlWS.console_command 实现（ctrl = ControlWS）。"""
    cmd = msg.get("cmd")
    rid = _req_id(msg)
    if cmd in RELAY_CMDS:
        wire = {"cmd": cmd, "req_id": rid, "payload": _payload(msg)}
        if ctrl.relay_to_client(wire):
            await ctrl._hub_inject("cmd.received", {"cmd": cmd, "req_id": rid,
                                                    "relayed": True})
            return _ok(rid, {"relayed": True})
        return _nack(rid, "client_offline")
    if cmd in RUN_CMDS:
        p = _payload(msg)
        run_id = p.get("run_id")
        if not run_id:
            return _nack(rid, "missing_run_id")
        if ctrl._sink_rotate is None:
            return _nack(rid, "sink_not_attached")
        meta = {"label": p.get("label")} if p.get("label") else None
        r = ctrl._sink_rotate(cmd, str(run_id), meta)
        if hasattr(r, "__await__"):
            await r
        await ctrl._hub_inject("cmd.received", {"cmd": cmd, "req_id": rid, "run_id": run_id})
        return _ok(rid, {"run_id": run_id})
    return _nack(rid, "unknown_cmd")
