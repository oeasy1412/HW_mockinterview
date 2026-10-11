"""控制通道客户端助手（EXT-4：一切命令统一经 server:9300，server 按 target 路由）。

线形状（与 03 控制面执行器约定，2026-10-12 口径）：
  {"cmd": "...", "req_id": "...", "payload": {...}}    # payload 字段 = schema 规范字段
响应：{"resp": "ok"|"err", "req_id": ..., "payload": {...}}；ACK 里 applied_ms 记录切分时延。

INJECT_WEAK_NET 语义（执行器适配层）：rate_mbps<=0 → shaper.clear()（0=显式清除，
全执行体归一口径，B2-01③）；
ttl_s>0 = 到期自动清除定时器；ttl_s<=0 且 rate>0 = 保持到下一条命令。
注意 net_lag200 纯延迟档：schema/执行器把 rate 0 视作清除 → 用 1000Mbps 中性桶
（45KB 帧在 1Gbps 下等待 ≈0.36ms，物理等价不限速）+ latency 表达。
"""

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
    """预设 → INJECT_WEAK_NET payload。rate 0 且有延迟/丢包 → 1000Mbps 中性桶
    （执行器把 rate<=0 解释为整体清除，无法表达纯延迟档）；rate 0 且无其他项 → 清除载荷。"""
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
    """server:9300 控制通道会话（asyncio websockets）。

    用法：
        async with ControlSession(uri) as cs:
            await cs.send("FORCE_TIER", {"tier": "L3", "ttl_s": 210})
    每条命令记录 (t, cmd, payload, resp) 供 runner 落 notes；ACK 的 applied_ms 单独收集。
    """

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
        """落盘轮转标记（EXT-4）；server 不支持时 WARN 降级——cells_index.csv 兜底 join。"""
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

