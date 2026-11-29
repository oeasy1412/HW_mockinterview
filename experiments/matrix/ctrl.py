"""控制通道客户端助手：一切命令统一经 server:9300，server 按 target 路由（命令中继外观）。
线形状 {"cmd","req_id","payload"} → {"resp","req_id","payload"}；rate_mbps<=0 = 显式清除，ttl_s>0 = 到期自动清除。"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from common.util.config import load_toml  # noqa: E402  (repo root 由调用方注入)

DEFAULT_BW_DIR = "configs/profiles"


def load_net_profile(name: str, bw_dir: str | Path = DEFAULT_BW_DIR) -> dict[str, Any]:
    """configs/profiles/<name>.toml → [weaknet] 段；缺 target 视为 media。"""
    p = Path(bw_dir) / f"{name}.toml"
    data = load_toml(p).get("weaknet", {})
    if data.get("target", "media") != "media":
        raise ValueError(f"{p}: 限速预设 target 必须=media（铁律 ADR-C3，只限 :9000）")
    return data


def weaknet_payload(profile: dict[str, Any], ttl_s: float) -> dict[str, Any]:
    """预设 → INJECT_WEAK_NET payload；纯延迟档用 1000Mbps 中性桶过 rate>0 门槛（物理等价不限速）。"""
    rate = float(profile.get("rate_mbps", 0) or 0)
    latency = float(profile.get("latency_ms", 0) or 0)
    jitter = float(profile.get("jitter_ms", 0) or 0)
    loss = float(profile.get("loss_pct", 0) or 0)
    if rate <= 0 and (latency > 0 or jitter > 0 or loss > 0):
        rate = 1000.0  # 中性桶：物理等价不限速，只为过 schema/执行器的 rate>0 门槛
    return {"rate_mbps": rate, "latency_ms": latency, "jitter_ms": jitter,
            "loss_pct": loss, "target": "media", "ttl_s": ttl_s}


def clear_payload() -> dict[str, Any]:
    """显式清除注入（执行器：rate_mbps<=0 → shaper.clear()）。"""
    return {"rate_mbps": 0, "latency_ms": 0, "jitter_ms": 0, "loss_pct": 0,
            "target": "media", "ttl_s": 0}


class ControlSession:
    """server:9300 控制通道会话；记录每条命令 (t, cmd, payload, resp) 供 runner 落 notes。
    注意：仅适合短交互（连上→发→收→关）；长空闲会话会被 websockets keepalive 判死
    （1011 ping timeout），runner 场景请用下方 send_cmd/begin_run_cmd/end_run_cmd。"""

    def __init__(self, uri: str, recv_timeout: float = 5.0) -> None:
        self.uri = uri
        self.recv_timeout = recv_timeout
        self.ws: Any = None
        self.log: list[dict[str, Any]] = []
        self.applied_ms: list[float] = []

    async def __aenter__(self) -> "ControlSession":
        import websockets
        self.ws = await websockets.connect(self.uri, open_timeout=5, close_timeout=2)
        # 首消息必须声明 console 角色：ControlWS 按首消息分流（hello=client /
        # role=console），裸 cmd 首消息会被忽略并关闭（命令全丢、连接 1000 断开）
        await self.ws.send(json.dumps({"t": "role", "role": "console",
                                       "session": "runner"}))
        return self

    async def __aexit__(self, *exc) -> None:
        if self.ws is not None:
            await self.ws.close()

    async def _drain(self, deadline: float) -> dict[str, Any] | None:
        """读到 deadline 前的最后一条响应；ACK.applied_ms 顺手收集。"""
        got = None
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                return got
            try:
                raw = await asyncio.wait_for(self.ws.recv(), remain)
            except Exception:
                return got
            try:
                msg = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(msg, dict):
                applied = msg.get("applied_ms")
                if applied is not None:
                    self.applied_ms.append(float(applied))
                got = msg
                if msg.get("cmd") == "ACK" or "resp" in msg:
                    return got

    async def send(self, cmd: str, payload: dict[str, Any],
                   *, wait_resp: bool = True) -> dict[str, Any] | None:
        """发 envelope 命令；等响应（超时返回 None 并记 warn）。"""
        req_id = uuid.uuid4().hex[:8]
        wire = json.dumps({"cmd": cmd, "req_id": req_id, "payload": payload})
        t0 = time.monotonic()
        await self.ws.send(wire)
        resp = None
        if wait_resp:
            resp = await self._drain(time.monotonic() + self.recv_timeout)
        entry = {"t": time.monotonic() - t0, "cmd": cmd, "payload": payload,
                 "req_id": req_id, "resp": resp}
        self.log.append(entry)
        ok = (resp or {}).get("resp", "ok" if not wait_resp else None)
        if resp is not None and ok not in ("ok", None) and resp.get("ok") is not True \
                and resp.get("cmd") != "ACK":
            print(f"[ctrl] WARN {cmd} 响应异常: {json.dumps(resp, ensure_ascii=False)[:200]}")
        return resp

    async def begin_run(self, run_id: str, label: str) -> None:
        """落盘轮转标记；server 不支持时 WARN 降级——cells_index.csv 兜底 join。"""
        try:
            resp = await self.send("BEGIN_RUN", {"run_id": run_id, "label": label},
                                   wait_resp=False)
        except Exception as e:
            print(f"[ctrl] WARN BEGIN_RUN 不被接受（{type(e).__name__}: {e}）；"
                  f"降级 cells_index.csv 兜底 join", file=sys.stderr)
            self.log.append({"cmd": "BEGIN_RUN", "payload": {"run_id": run_id,
                                                             "label": label},
                             "resp": None, "error": str(e)})
            return
        if resp is None:
            print(f"[ctrl] note: BEGIN_RUN 无响应（sink 轮转能力以 server 实现为准）")

    async def end_run(self, run_id: str) -> None:
        try:
            await self.send("END_RUN", {"run_id": run_id}, wait_resp=False)
        except Exception as e:
            print(f"[ctrl] WARN END_RUN: {e}", file=sys.stderr)



# ---- 一次性命令助手（方案 A：会话存活修复）----
# 背景：常驻 ControlSession 在场景 90s+12s 空闲窗口被 websockets keepalive 判死
# （1011 ping timeout），BEGIN/END_RUN 全丢、轮转失效。改为每条命令新开连接
# （console 握手 → 发送 → 收响应 → 关闭），连接存活期毫秒级，天然不会死；
# 连接开销毫秒级可忽略，协议语义不变（{"cmd","req_id","payload"}→{"resp",...}）。

async def send_cmd(uri: str, cmd: str, payload: dict[str, Any], *,
                   recv_timeout: float = 5.0) -> dict[str, Any] | None:
    """新开一条控制连接发单条命令；返回匹配 req_id 的响应，超时/断连返回 None。"""
    import websockets
    req_id = uuid.uuid4().hex[:8]
    async with websockets.connect(uri, open_timeout=5, close_timeout=2) as ws:
        # 首消息必须声明 console 角色（ControlWS 按首消息分流，裸 cmd 连接会被关闭）
        await ws.send(json.dumps({"t": "role", "role": "console", "session": "runner"}))
        await ws.send(json.dumps({"cmd": cmd, "req_id": req_id, "payload": payload}))
        deadline = time.monotonic() + recv_timeout
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                return None  # 超时（含 console 首推 snapshot 等无关消息被跳过）
            try:
                raw = await asyncio.wait_for(ws.recv(), remain)
            except Exception:
                return None
            try:
                msg = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(msg, dict) and msg.get("req_id") == req_id \
                    and ("resp" in msg or msg.get("cmd") == "ACK"):
                return msg


async def begin_run_cmd(uri: str, run_id: str, label: str) -> None:
    """落盘轮转标记（一次性连接）；server 不支持时 WARN 降级——cells_index.csv 兜底 join。"""
    try:
        resp = await send_cmd(uri, "BEGIN_RUN", {"run_id": run_id, "label": label},
                              recv_timeout=2.0)
    except Exception as e:
        print(f"[ctrl] WARN BEGIN_RUN 不被接受（{type(e).__name__}: {e}）；"
              f"降级 cells_index.csv 兜底 join", file=sys.stderr)
        return
    if resp is None:
        print(f"[ctrl] note: BEGIN_RUN 无响应（sink 轮转能力以 server 实现为准）")


async def end_run_cmd(uri: str, run_id: str) -> None:
    """落盘收口标记（一次性连接）；失败 WARN 不抛——收口失败不阻断 runner 主流程。"""
    try:
        await send_cmd(uri, "END_RUN", {"run_id": run_id}, recv_timeout=2.0)
    except Exception as e:
        print(f"[ctrl] WARN END_RUN: {e}", file=sys.stderr)
