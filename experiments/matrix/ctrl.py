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
    """server:9300 控制通道会话；记录每条命令 (t, cmd, payload, resp) 供 runner 落 notes。"""

    def __init__(self, uri: str, recv_timeout: float = 5.0) -> None:
        self.uri = uri
        self.recv_timeout = recv_timeout
        self.ws: Any = None
        self.log: list[dict[str, Any]] = []
        self.applied_ms: list[float] = []

    async def __aenter__(self) -> "ControlSession":
        import websockets
        self.ws = await websockets.connect(self.uri, open_timeout=5, close_timeout=2)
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

