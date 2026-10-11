"""控制台后端（T11）：:8000 = /api/snapshot + /healthz + console/ 静态托管。

环境事实修正：venv 无 fastapi/uvicorn 且禁 pip install → 以 stdlib http.server 实现
（ThreadingHTTPServer 后台线程）。

B2-11 归一口径：本模块整体拥有 :8000；/healthz 由调用方经 healthz_fn 注入（生产档
__main__ 一份、demo 一份）。Gateway 的内置 HTTP 接缝（_process_http/_http_conn/
serve_http/HttpHook + ServerConfig.console_port）已随集成收官摘除——:8000 仅剩
本模块一个监听者。
    srv = start_console_http(fsm_provider, healthz_fn=...)   # 非阻塞
    ...
    stop_console_http(srv)
"""

from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Final
from functools import partial

from pathlib import Path

CONSOLE_DIR: Final[Path] = Path(__file__).resolve().parent.parent / "console"


def build_handler(fsm_provider: Callable[[], dict],
                  healthz_fn: Callable[[], dict] | None = None):
    class ConsoleHandler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(CONSOLE_DIR), **kw)

        def log_message(self, fmt, *args):  # 静默访问日志
            pass

        def _json(self, code: int, obj: dict) -> None:
            blob = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/snapshot":
                try:
                    snap = fsm_provider()
                except Exception as e:
                    self._json(503, {"detail": f"fsm unavailable: {e}"})
                    return
                self._json(200, snap)
                return
            if path == "/healthz":
                if healthz_fn is None:
                    self._json(503, {"status": "no_healthz_provider"})
                    return
                try:
                    self._json(200, healthz_fn())
                except Exception as e:
                    self._json(503, {"status": "error", "detail": str(e)})
                return
            super().do_GET()

    return ConsoleHandler


def start_console_http(fsm_provider: Callable[[], dict], *,
                       healthz_fn: Callable[[], dict] | None = None,
                       host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), build_handler(fsm_provider, healthz_fn))
    import threading
    threading.Thread(target=srv.serve_forever, daemon=True, name="console-http").start()
    return srv


def stop_console_http(srv: ThreadingHTTPServer) -> None:
    srv.shutdown()
    srv.server_close()
