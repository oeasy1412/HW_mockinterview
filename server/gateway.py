"""Gateway —— 三端口事件循环宿主：:9000 数据面 + :9300 控制 + :9301 遥测。
:10300（console + API）唯一属主 = console_api，本模块不监听任何 HTTP 端口。
"""
# 铁律：限速只施加于 :9000 媒体流；:9300/:9301 永不限速——弱网下观测与决策通道必须存活。

from __future__ import annotations

import asyncio
import signal
import threading
from pathlib import Path
from typing import Any, Callable

import websockets
from websockets.asyncio.server import Server

from common.util.config import load_toml
from common.util.logging import get_logger

from .remote_host.applier import ServerApplier
from .remote_host.gateway_dataplane import DataplaneGateway
from .remote_host.pools import EnginePools

log = get_logger("server.gateway")

ConnHandler = Callable[[Any], Any]  # async def handler(ws) —— 连接建立后整体移交


class ServerConfig:
    """dev_server.toml 反序列化（宽松：未知表忽略）。"""

    def __init__(self, raw: dict[str, Any]) -> None:
        server = raw.get("server", {})
        self.host: str = server.get("host", "127.0.0.1")
        self.dataplane_port: int = int(server.get("dataplane_port", 9000))
        self.control_port: int = int(server.get("control_port", 9300))
        self.telemetry_port: int = int(server.get("telemetry_port", 9301))
        self.console_port: int = int(server.get("console_port", 10300))
        dp = raw.get("dataplane", {})
        self.max_sessions: int = int(dp.get("max_sessions", 1))
        m = raw.get("models", {})
        self.pools_kwargs: dict[str, Any] = {
            "paraformer_dir": m.get("paraformer_dir", "models/asr_paraformer"),
            "zipformer_dir": m.get("zipformer_dir", "models/asr_zipformer14m"),
            "laya_dir": m.get("laya_dir", "models/laya_multilingual/laya"),
            "rubrics_dir": m.get("rubrics_dir", "configs/rubrics"),
            "paraformer_threads": int(raw.get("asr", {}).get("paraformer_threads", 4)),
            "zipformer_threads": int(raw.get("asr", {}).get("zipformer_threads", 2)),
            "preload_laya": bool(raw.get("score", {}).get("preload", True)),
        }
        warm = raw.get("pose", {}).get("warm_tiers", ["c1", "c2"])
        self.pools_kwargs["pose_tiers"] = tuple(warm)
        self.probe_alpha: float = float(raw.get("probe", {}).get("alpha", 0.3))
        self.sink_results_dir: str = str(raw.get("sink", {}).get("results_dir", "experiments/results"))


def load_server_config(path: str | Path) -> ServerConfig:
    return ServerConfig(load_toml(path))


class Gateway:
    """装配 + 生命周期。``run()`` 阻塞直至 stop；``serve_in_thread`` 供测试/脚本。"""

    def __init__(self, cfg: ServerConfig) -> None:
        self.cfg = cfg
        self.pools = EnginePools(**cfg.pools_kwargs)
        self.dataplane = DataplaneGateway(cfg.host, cfg.dataplane_port, self.pools,
                                          max_sessions=cfg.max_sessions)
        self.applier = ServerApplier(self._get_hosts)
        self._servers: list[Server] = []
        self._control_handler: ConnHandler | None = None
        self._telemetry_handler: ConnHandler | None = None
        self._stop_ev = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None  # run_async 钉死；stop 跨线程用

    # ------------------------------------------------------------------ 挂载点

    def _get_hosts(self) -> tuple[Any, Any, Any] | None:
        sids = list(self.dataplane.sessions)
        if not sids:
            return None
        s = self.dataplane.sessions[sids[0]]
        return s.pose, s.asr, s.score

    def serve_control(self, handler: ConnHandler) -> None:
        """:9300 控制面回调（由装配方注入，连接建立后整体移交）。"""
        self._control_handler = handler

    def serve_telemetry(self, handler: ConnHandler) -> None:
        """:9301 遥测面回调注入。"""
        self._telemetry_handler = handler

    # ------------------------------------------------------------------ 运行

    async def run_async(self, ready: threading.Event | None = None) -> None:
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._stop_ev = asyncio.Event()
        for signame in ("SIGINT", "SIGTERM"):
            try:
                loop.add_signal_handler(getattr(signal, signame), self._stop_ev.set)
            except (NotImplementedError, RuntimeError):
                pass  # Windows：信号走 KeyboardInterrupt
        self._servers.append(await self.dataplane.serve())
        for port, handler in ((self.cfg.control_port, self._control_handler),
                              (self.cfg.telemetry_port, self._telemetry_handler)):
            if handler is not None:
                self._servers.append(await websockets.serve(
                    handler, self.cfg.host, port, compression=None, max_size=None))
                log.info("port :%s mounted", port)
        if ready is not None:
            ready.set()
        await self._stop_ev.wait()
        await self.shutdown()

    async def shutdown(self) -> None:
        for s in self._servers:
            s.close()
        for s in self._servers:
            try:
                await s.wait_closed()
            except Exception:  # noqa: BLE001
                pass
        await self.dataplane.close()
        log.info("gateway shut down")

    def stop(self) -> None:
        if self._stop_ev.is_set():
            return
        # Event.set 只能唤醒其 loop 内的 waiter；非循环线程必须经 call_soon_threadsafe
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._stop_ev.set)
        else:
            self._stop_ev.set()

    def run(self, ready: threading.Event | None = None) -> None:
        asyncio.run(self.run_async(ready))

    def serve_in_thread(self) -> threading.Event:
        """测试/脚本：后台线程起全套端口，返回 ready Event。stop() 请求退出。"""
        ready = threading.Event()
        t = threading.Thread(target=self.run, args=(ready,), name="gateway", daemon=True)
        t.start()
        if not ready.wait(timeout=120):
            raise RuntimeError("gateway failed to become ready in 120s")
        return ready
