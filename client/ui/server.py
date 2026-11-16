"""面试者 UI 服务器：:8800 仅 127.0.0.1 回环（host 断言拒启），websockets 单栈——同端口出静态页，WS /ws 做事件下行。
帧协议：文本帧=一条 JSON 事件；二进制帧=1B kind + payload（0x01=骨架 528B float32 LE，0x02=JPEG 缩略图）。"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from websockets.http11 import Headers, Request, Response
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from common.util.config import resolve_repo_path

KIND_SKELETON = 0x01   # payload = 528B = 33×4 float32 LE
KIND_THUMBNAIL = 0x02  # payload = JPEG bytes

SUBSCRIBER_QUEUE_MAX = 64  # 每订阅者有界队列；慢订阅者丢旧帧，不阻塞发布者

_HTML_TYPE = "text/html; charset=utf-8"
_JS_TYPE = "application/javascript"


class UiEventBus:
    """asyncio 原生 fan-out 广播：publish 一次投递到每个订阅者的有界队列（满丢最旧保最新）。
    线程安全桥：首个 loop 线程 publish 惰性钉死 _loop，非 loop 线程经 call_soon_threadsafe 回投——_offer/_subs 恒在 loop 线程跑，避免丢唤醒与集合竞态。"""

    def __init__(self, queue_max: int = SUBSCRIBER_QUEUE_MAX) -> None:
        self._subs: set[asyncio.Queue[str | bytes]] = set()
        self._queue_max = queue_max
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: int | None = None

    @property
    def subscriber_count(self) -> int:
        return len(self._subs)

    def subscribe(self) -> asyncio.Queue[str | bytes]:
        """登记一个订阅者，返回其帧队列（元素：str=JSON 文本帧 / bytes=二进制帧）。"""
        q: asyncio.Queue[str | bytes] = asyncio.Queue(maxsize=self._queue_max)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[str | bytes]) -> None:
        self._subs.discard(q)

    def publish(self, event: dict) -> None:
        """JSON 事件 → 文本帧广播。"""
        self._dispatch(json.dumps(event, ensure_ascii=False, separators=(",", ":")))

    def publish_binary(self, kind: int, payload: bytes) -> None:
        """二进制帧广播：1B kind + payload。"""
        if not 0 <= kind <= 0xFF:
            raise ValueError(f"binary kind must fit u8, got {kind}")
        self._dispatch(bytes((kind,)) + bytes(payload))

    def bind(self) -> None:
        """在指定 loop 线程显式钉死所属 loop（必须在数据面线程首次 publish 前调用）。"""
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
            self._loop_thread = threading.get_ident()

    def _bind_loop(self) -> None:
        """惰性绑定所属 loop：首个 loop 线程 publish 钉死（构造方可能在 loop 外）。"""
        if self._loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return  # 无 loop 上下文：纯同步使用（直投语义）
            self._loop = loop
            self._loop_thread = threading.get_ident()

    def _dispatch(self, frame: str | bytes) -> None:
        """loop 线程直投（快路径不变）；跨线程经 call_soon_threadsafe 桥接。"""
        self._bind_loop()
        if self._loop is not None and threading.get_ident() != self._loop_thread:
            try:
                self._loop.call_soon_threadsafe(self._offer, frame)
            except RuntimeError:
                self._offer(frame)  # loop 已退出（装配收尾竞态）：语义同修复前
            return
        self._offer(frame)

    def _offer(self, frame: str | bytes) -> None:
        for q in tuple(self._subs):
            if q.full():
                q.get_nowait()  # 丢最旧，保最新
            q.put_nowait(frame)


class _FlushAbortTransport:
    """把 transport.abort() 改为"先冲刷写缓冲再关闭"的薄代理：Windows Proactor 写异步投递，abort 会丢掉未发出的 HTTP 响应（浏览器只见空响应）；另挂 1s 兜底强断防悬挂。"""

    def __init__(self, inner: asyncio.BaseTransport) -> None:
        self._inner = inner

    def abort(self) -> None:
        inner = self._inner
        inner.close()
        asyncio.get_running_loop().call_later(1.0, inner.abort)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._inner, name)


class UiServerConnection(ServerConnection):
    """UIServer 专用连接：仅把 transport 包一层 abort 语义修正（HTTP 静态路径）。"""

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        super().connection_made(_FlushAbortTransport(transport))


class UIServer:
    """websockets 单栈 HTTP + WS 服务器：静态页 + /ws 事件下行；host 必须 127.0.0.1，port=0 取随机端口。"""

    def __init__(
        self,
        bus: UiEventBus,
        host: str = "127.0.0.1",
        port: int = 8800,
        static_dir: str | Path | None = None,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError(f"UIServer 只允许绑定 127.0.0.1（不出回环），got {host!r}")
        self.bus = bus
        self.host = host
        self.port = int(port)
        self.static_dir = (
            Path(static_dir) if static_dir is not None else resolve_repo_path("client/ui/static")
        )
        self._server = None  # websockets.asyncio.server.Server

    async def serve(self) -> None:
        """启动监听并在绑定完成后返回（连接处理挂在后台 task）；stop() 优雅关停。"""
        if self._server is not None:
            raise RuntimeError("UIServer 已在服务")
        server = await serve(
            self._on_ws,
            self.host,
            self.port,
            compression=None,  # 二进制小消息，permessage-deflate 只加 CPU 与时延
            max_size=None,
            process_request=self._process_request,
            create_connection=UiServerConnection,
        )
        self._server = server
        self.port = server.sockets[0].getsockname()[1]  # port=0 时回填实际端口

    async def stop(self) -> None:
        """优雅关停：停止 accept，以 1001 Going Away 关闭既有连接。"""
        server, self._server = self._server, None
        if server is not None:
            server.close()
            await server.wait_closed()

    # ---- HTTP 静态 ----

    def _process_request(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        path = request.path.split("?", 1)[0]
        if path == "/ws":
            return None  # 继续 WS 升级
        if request.method == "GET" and path == "/":
            return self._file_response("index.html", _HTML_TYPE)
        if request.method == "GET" and path == "/app.js":
            return self._file_response("app.js", _JS_TYPE)
        return self._plain_response(404, "Not Found", b"not found\n")

    def _file_response(self, name: str, content_type: str) -> Response:
        try:
            body = (self.static_dir / name).read_bytes()
        except OSError as e:
            return self._plain_response(500, "Internal Server Error", f"static missing: {e}\n".encode())
        return Response(
            200,
            "OK",
            Headers(
                [
                    ("Content-Type", content_type),
                    ("Content-Length", str(len(body))),
                    ("Cache-Control", "no-store"),
                ]
            ),
            body,
        )

    @staticmethod
    def _plain_response(status: int, reason: str, body: bytes) -> Response:
        return Response(
            status,
            reason,
            Headers(
                [
                    ("Content-Type", "text/plain; charset=utf-8"),
                    ("Content-Length", str(len(body))),
                ]
            ),
            body,
        )

    # ---- WS 下行 ----

    async def _on_ws(self, conn: ServerConnection) -> None:
        """注册 bus 订阅，循环转发帧直到断开（连接关闭与取帧竞争等待，防僵尸订阅）。"""
        q = self.bus.subscribe()
        closed = asyncio.ensure_future(conn.wait_closed())
        getter: asyncio.Future[str | bytes] | None = None
        try:
            while not closed.done():
                getter = asyncio.ensure_future(q.get())
                await asyncio.wait({getter, closed}, return_when=asyncio.FIRST_COMPLETED)
                if closed.done() and not getter.done():
                    break
                await conn.send(await getter)  # 已断开 → ConnectionClosed
        except ConnectionClosed:
            pass
        finally:
            if getter is not None:
                getter.cancel()
            closed.cancel()
            self.bus.unsubscribe(q)
