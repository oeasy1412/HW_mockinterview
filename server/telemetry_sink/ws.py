""":9301 遥测 WS 处理逻辑（挂载 Gateway.serve_telemetry(handler)）。
入向 client 上报 → hub.publish；出向 hub 扇出订阅事件给本连接。
"""

from __future__ import annotations

import asyncio
import json

import websockets

from common.schema.telemetry import TelemetryEvent
from common.telemetry import wire_kind
from common.util.logging import get_logger
from .hub import TelemetryHub

log = get_logger("telemetry.ws")


def telemetry_handler(hub: TelemetryHub):
    """返回 async handler(ws)：双向——收→hub；hub→本连接（排除自echo）。"""

    async def handler(ws) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=4096)
        hub.subscribe_q(q)
        sender_task = asyncio.create_task(_pump(hub, q, ws))
        try:
            async for raw in ws:
                # client 批量帧=多行 JSONL（reporter._send_batch 一次帧发多条）；
                # 整帧 model_validate_json 会把整批丢掉（只有零星单事件帧幸存）——必须逐行解析
                for line in str(raw).split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = TelemetryEvent.model_validate_json(line)
                    except Exception as e:
                        log.warning("telemetry rx parse FAIL kind? line=%s err=%s",
                                    line[:120], e)  # R2 观测
                        continue  # 非法行丢弃（不中断通道）
                    if ev.kind == "placement.changed":  # R2 观测
                        log.info("server rx placement.changed seq=%s side=%s", ev.seq, ev.side)
                    await hub.publish(ev, exclude=q)
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception:
            log.debug("telemetry rx loop failed", exc_info=True)
        finally:
            sender_task.cancel()
            hub.unsubscribe_q(q)

    return handler


async def _pump(hub: TelemetryHub, q: asyncio.Queue, ws) -> None:
    """hub → socket 出向泵。"""
    try:
        while True:
            ev = await q.get()
            await ws.send(ev.model_dump_json() + "\n")
    except Exception:
        log.debug("telemetry pump ended", exc_info=True)
