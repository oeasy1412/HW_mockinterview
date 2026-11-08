"""控制台后端：:8300 唯一属主（/api/snapshot + /healthz + console/ 静态），stdlib 实现。
外观模式：Gateway 不含任何 HTTP 接缝，:8300 仅本模块一个监听者。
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

        def end_headers(self):  # 静态文件禁缓存：改了 js/css 刷新即生效，防旧缓存白屏
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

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
                       host: str = "127.0.0.1", port: int = 8300) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), build_handler(fsm_provider, healthz_fn))
    import threading
    threading.Thread(target=srv.serve_forever, daemon=True, name="console-http").start()
    return srv


def stop_console_http(srv: ThreadingHTTPServer) -> None:
    srv.shutdown()
    srv.server_close()
