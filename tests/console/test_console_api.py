"""控制台 API 测试：/api/snapshot 契约字段集 + fsm_provider 异常 → 503 + /healthz + 静态页。"""

from __future__ import annotations

import json
import urllib.request

from server.console_api import CONSOLE_DIR, start_console_http, stop_console_http


def _snap() -> dict:
    return {
        "ts_ms": 1.0, "state": "STABLE", "tier": "L2", "epoch": 44,
        "assignments": {"pose": {"side": "client"}},
        "client_connected": True,
        "thresholds": {"bw_l1_down": 1.2},
        "uptime_s": 123.4,
    }


def _get(url: str):
    with urllib.request.urlopen(url, timeout=3) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def test_snapshot_contract_fields():
    srv = start_console_http(_snap, port=0)
    port = srv.server_address[1]
    try:
        status, body = _get(f"http://127.0.0.1:{port}/api/snapshot")
        assert status == 200
        assert set(body) >= {"ts_ms", "state", "tier", "epoch", "assignments",
                             "client_connected", "thresholds", "uptime_s"}
        assert body["tier"] == "L2"
    finally:
        stop_console_http(srv)


def test_snapshot_503_on_provider_failure():
    def boom():
        raise RuntimeError("fsm dead")

    srv = start_console_http(boom, port=0)
    port = srv.server_address[1]
    try:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/snapshot", timeout=3)
            assert False, "expected 503"
        except urllib.error.HTTPError as e:
            assert e.code == 503
    finally:
        stop_console_http(srv)


def test_healthz_and_static_index():
    srv = start_console_http(_snap, healthz_fn=lambda: {"status": "ok", "epoch": 7}, port=0)
    port = srv.server_address[1]
    try:
        status, body = _get(f"http://127.0.0.1:{port}/healthz")
        assert status == 200 and body["status"] == "ok" and body["epoch"] == 7
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as r:
            html = r.read().decode("utf-8")
        assert "app.js" in html and "控制台" in html
    finally:
        stop_console_http(srv)


def test_console_dir_points_at_repo_console():
    assert CONSOLE_DIR.name == "console"
    assert (CONSOLE_DIR / "index.html").exists()
