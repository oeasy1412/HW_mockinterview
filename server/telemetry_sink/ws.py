""":9301 遥测 WS 处理逻辑（挂载 Gateway.serve_telemetry(handler)）。

入向：client 上报 JSON 行 → TelemetryEvent → hub.publish（不含回显给发送者）。
出向：hub 扇出订阅事件给本连接（console 订阅即收）。
"""

from __future__ import annotations

import asyncio
import json

import websockets

from common.schema.telemetry import TelemetryEvent
from common.telemetry import wire_kind
from .hub import TelemetryHub


def telemetry_handler(hub: TelemetryHub):
    """返回 async handler(ws)：双向——收→hub；hub→本连接（排除自echo）。"""

    async def handler(ws) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=4096)
        hub.subscribe_q(q)
        sender_task = asyncio.create_task(_pump(hub, q, ws))
        try:
            async for raw in ws:
                try:
                    ev = TelemetryEvent.model_validate_json(raw)
                except Exception:
                    continue  # 非法行丢弃（不中断通道）
                await hub.publish(ev, exclude=q)
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception:
            pass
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
        return
