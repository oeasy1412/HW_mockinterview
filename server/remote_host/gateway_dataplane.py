"""DataplaneGateway —— :9000 数据面 WS 服务（信封解析 + 分发 + probe 回声 + 单会话）。"""

from __future__ import annotations

import asyncio
import socket
import threading
from typing import Any, AsyncIterator

import websockets
from websockets.asyncio.server import Server, ServerConnection
from websockets.exceptions import ConnectionClosed

from common.schema.messages import (
    PROTO_VER,
    FrameError,
    MsgType,
    Envelope,
    unpack_envelope,
)
from common.util.clock import MonoClock
from common.util.logging import get_logger

from .asr_host import AsrHost
from .pools import EnginePools
from .pose_host import PoseHost
from .score_host import ScoreHost
from .session import DataSession

log = get_logger("dataplane.gateway")

_HANDSHAKE_TIMEOUT_S = 5.0
_POSE_DOWN_DEPTH = 2  # 下行关键点丢旧留新


class DownlinkGate:
    """下行门控：0x12 丢旧留新深度 2，其余不丢（容量 1024 超限丢弃+计数）；writer task 独占出站。"""

    def __init__(self, loop: asyncio.AbstractEventLoop, ws_send, on_drop) -> None:
        self._loop = loop
        self._ws_send = ws_send
        self._pose_pending: list[tuple[int, bytes]] = []
        self._n = 0
        self.on_drop = on_drop
        self._draining = False

    def submit(self, mtype: int, buf: bytes) -> None:
        self._loop.call_soon_threadsafe(self._enqueue, mtype, buf)

    def _enqueue(self, mtype: int, buf: bytes) -> None:
        if mtype == MsgType.POSE_KPTS_DOWN:
            self._pose_pending.append((mtype, buf))
            while len(self._pose_pending) > _POSE_DOWN_DEPTH:
                self._pose_pending.pop(0)
                self.on_drop("pose_down")
            if self._draining:
                return
            self._draining = True
            asyncio.ensure_future(self._flush_pose())
        else:
            self._n += 1
            if self._n > 1024:
                self._n -= 1
                self.on_drop("downlink_overflow")
                return
            asyncio.ensure_future(self._send(buf))

    async def _flush_pose(self) -> None:
        try:
            while self._pose_pending:
                mtype, buf = self._pose_pending.pop(0)
                await self._ws_send(buf)
        except Exception:  # noqa: BLE001 - 连接关闭路径
            pass
        finally:
            self._draining = False

    async def _send(self, buf: bytes) -> None:
        self._n -= 1
        try:
            await self._ws_send(buf)
        except Exception:  # noqa: BLE001
            pass


class DataplaneGateway:
    """:9000 数据面。单进程多连接，但 session_id 唯一（第二个连接同 sid → bad_session）。"""

    def __init__(self, host: str, port: int, pools: EnginePools, *,
                 clock: MonoClock | None = None, max_sessions: int = 1) -> None:
        self.host = host
        self.port = port
        self.pools = pools
        self.clock = clock or MonoClock()
        self.max_sessions = max_sessions
        self.sessions: dict[int, DataSession] = {}
        self.on_session_open: Any = None  # ServerApplier 挂钩
        self.on_session_close: Any = None
        self._server: Server | None = None
        self.drops = {"pose_down": 0, "downlink_overflow": 0, "bad_frames": 0, "bad_sessions": 0}

    @property
    def bound_port(self) -> int:
        """:9000 实际绑定端口（port=0 时由内核分配；serve() 后可读）。"""
        assert self._server is not None and self._server.sockets
        return self._server.sockets[0].getsockname()[1]

    # ------------------------------------------------------------------ 生命周期

    async def serve(self) -> Server:
        self._server = await websockets.serve(
            self._on_conn, self.host, self.port,
            compression=None, max_size=None, ping_interval=10, ping_timeout=3,
        )
        log.info("dataplane :%s ready", self.port)
        return self._server

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        for s in list(self.sessions.values()):
            s.close()

    # ------------------------------------------------------------------ 连接处理

    def _set_nodelay(self, conn: ServerConnection) -> None:
        try:
            sock = conn.transport.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:  # noqa: BLE001
            pass

    async def _on_conn(self, conn: ServerConnection) -> None:
        self._set_nodelay(conn)
        # ---- 握手：首帧必须 SESSION_OPEN
        try:
            raw = await asyncio.wait_for(conn.recv(), timeout=_HANDSHAKE_TIMEOUT_S)
        except (asyncio.TimeoutError, ConnectionClosed):
            return
        try:
            env = unpack_envelope(raw if isinstance(raw, (bytes, bytearray)) else str(raw).encode())
        except FrameError as e:
            self.drops["bad_frames"] += 1
            await conn.send(_error_buf(0, "bad_frame", str(e)))
            return
        if env.type != MsgType.SESSION_OPEN:
            await conn.send(_error_buf(env.session_id, "protocol", "first frame must be SESSION_OPEN"))
            return
        sid = env.session_id
        if sid in self.sessions or len(self.sessions) >= self.max_sessions:
            self.drops["bad_sessions"] += 1
            await conn.send(_error_buf(sid, "bad_session",
                                       f"session {sid} already active or capacity full"))
            await conn.close(code=4000, reason="bad_session")
            return

        # ---- 装配会话
        loop = asyncio.get_running_loop()
        gate = DownlinkGate(loop, conn.send, self._on_drop)
        session = DataSession(sid, lambda mtype, buf: gate.submit(mtype, buf), self.clock)
        session.pose = PoseHost(self.pools, session.send, self.clock)
        session.asr = AsrHost(self.pools, session.send, self.clock)
        session.score = ScoreHost(self.pools, session.send, self.clock)
        self.sessions[sid] = session
        # 从注册起整体包 try/finally：accept 下发瞬间断开等异常也必须清 session、停 host 线程
        # （否则 max_sessions=1 下后续连接永久 bad_session）；帧循环正常路径共用同一 finally。
        try:
            if self.on_session_open is not None:
                self.on_session_open(session)
            log.info("session %s open (applied_epoch=%s, reconnect=%s)",
                     sid, env.meta.get("applied_epoch"), bool(env.flags & 0x01))
            await conn.send(_accept_buf(sid, self.clock.wall_ms(), self.pools.warm_status(), session))

            # ---- 帧循环
            async for raw in conn:
                rx_ms = self.clock.now_ms()
                if not isinstance(raw, (bytes, bytearray)):
                    self.drops["bad_frames"] += 1
                    session.send_error("bad_frame", "text frame on binary channel")
                    continue
                try:
                    env = unpack_envelope(raw)
                except FrameError as e:
                    self.drops["bad_frames"] += 1
                    session.send_error("bad_frame", str(e))
                    continue
                if env.session_id != sid:  # 线上错会话：ERROR + 继续跳过
                    session.send_error("bad_session", f"envelope sid {env.session_id} != {sid}")
                    continue
                session.handle(env, rx_ms)
        except ConnectionClosed:
            pass
        finally:
            self.sessions.pop(sid, None)
            session.close()
            if self.on_session_close is not None:
                self.on_session_close(session)
            log.info("session %s closed (rx=%s)", sid, session.stats["rx_total"])

    def _on_drop(self, kind: str) -> None:
        self.drops[kind] = self.drops.get(kind, 0) + 1


def _error_buf(sid: int, code: str, detail: str) -> bytes:
    from common.schema.messages import pack_envelope
    return pack_envelope(MsgType.ERROR_DOWN, session_id=sid & 0xFFFFFFFF, ref=0,
                         seq=0, ts_ms=0.0, meta={"code": code, "detail": detail},
                         payload=detail.encode("utf-8"))


def _accept_buf(sid: int, wall_ms: float, warm: dict[str, bool], session: DataSession) -> bytes:
    from common.schema.messages import pack_envelope
    return pack_envelope(MsgType.SESSION_ACCEPT, session_id=sid, ref=0, seq=0,
                         ts_ms=session.clock.now_ms(),
                         meta={"proto": PROTO_VER, "wall_ts_ms": wall_ms, "warm": warm})
