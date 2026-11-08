"""tools/hotkeys.py —— 演示全局热键（pynput GlobalHotKeys，免管理员，浏览器失焦仍生效）。

一切命令经 server:9300 下发（与控制台按钮同一路径——热键只是免鼠标的冗余触发器）；
ttl_s 到期自动回落是安全网（演示员忘按 F10 也不至于卡死档位）。

| 键  | 命令                                   | 演示锚点        |
|-----|----------------------------------------|-----------------|
| F1  | FORCE_TIER L0 ttl 300                  | 第三幕 00:00 初始态 |
| F2  | FORCE_TIER L1                          | —               |
| F3  | FORCE_TIER L2                          | —               |
| F4  | FORCE_TIER L3                          | —               |
| F5  | INJECT_WEAK_NET net_20m                | 第二幕切分对比    |
| F6  | INJECT_WEAK_NET net_5m                 | 00:20 限 6Mbps 用 inject.py --rate-mbps 6 |
| F7  | INJECT_WEAK_NET net_1m                 | 01:00           |
| F8  | INJECT_WEAK_NET rate 0.05（近似断流）  | 01:30           |
| F9  | INJECT_WEAK_NET net_lag200             | RTT 演示（加映） |
| F10 | 清除全部注入                           | 02:30 恢复      |
| ESC×2（1s 内连按两次）| 退出进程             | —               |

用法：
  ...\\python.exe tools\\hotkeys.py --control ws://127.0.0.1:9300 [--map 热键表.json]
环境变量 MOCKINTERV_DRY_RUN=1：只打印命令 JSON 不连接（联调前自测）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.matrix.ctrl import (  # noqa: E402
    ControlSession, clear_payload, load_net_profile, weaknet_payload,
)

BW_DIR = REPO_ROOT / "configs" / "profiles"


def default_map() -> dict[str, tuple[str, dict]]:
    return {
        "<f1>": ("FORCE_TIER", {"tier": "L0", "ttl_s": 300}),
        "<f2>": ("FORCE_TIER", {"tier": "L1", "ttl_s": 300}),
        "<f3>": ("FORCE_TIER", {"tier": "L2", "ttl_s": 300}),
        "<f4>": ("FORCE_TIER", {"tier": "L3", "ttl_s": 300}),
        "<f5>": ("INJECT_WEAK_NET", weaknet_payload(load_net_profile("net_20m", BW_DIR), ttl_s=300)),
        "<f6>": ("INJECT_WEAK_NET", weaknet_payload(load_net_profile("net_5m", BW_DIR), ttl_s=300)),
        "<f7>": ("INJECT_WEAK_NET", weaknet_payload(load_net_profile("net_1m", BW_DIR), ttl_s=300)),
        "<f8>": ("INJECT_WEAK_NET", weaknet_payload({"rate_mbps": 0.05}, ttl_s=300)),
        "<f9>": ("INJECT_WEAK_NET", weaknet_payload(load_net_profile("net_lag200", BW_DIR), ttl_s=300)),
        "<f10>": ("INJECT_WEAK_NET", clear_payload()),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="三幕演示全局热键（F1–F10，ESC×2 退出）")
    ap.add_argument("--control", default="ws://127.0.0.1:9300")  # 部署 IP 走 --control
    ap.add_argument("--map", help="热键表 JSON 覆盖（{\"<f7>\": [\"CMD\", {payload}]}）")
    return ap.parse_args()


class HotkeyApp:
    """控制通道跑在独立线程的 asyncio loop；pynput 回调线程安全投递命令。"""

    def __init__(self, uri: str, keymap: dict[str, tuple[str, dict]]) -> None:
        self.uri = uri
        self.keymap = keymap
        self.loop = asyncio.new_event_loop()
        self.session: ControlSession | None = None
        self.dry = os.environ.get("MOCKINTERV_DRY_RUN") == "1"
        self.thread = threading.Thread(target=self._run_loop, daemon=True)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._main())
        self.loop.run_forever()  # 保持 loop 存活接收 firesafe 投递

    async def _main(self) -> None:
        if self.dry:
            print("[hotkeys] DRY_RUN：命令只打印不发送")
            return
        try:
            self.session = await ControlSession(self.uri).__aenter__()
            print(f"[hotkeys] 控制通道已连接 {self.uri}")
        except Exception as e:
            print(f"[hotkeys] WARN 控制通道连接失败（{type(e).__name__}: {e}）——"
                  f"server 未起？热键打印命令但不生效", file=sys.stderr)
            self.session = None

    def start(self) -> None:
        self.thread.start()
        time.sleep(0.5)  # 等 loop 起与连接结果打印

    def fire(self, key: str) -> None:
        entry = self.keymap.get(key)
        if entry is None:
            return
        cmd, payload = entry
        wire = json.dumps({"cmd": cmd, "req_id": f"hotkey-{time.monotonic():.0f}",
                           "payload": payload}, ensure_ascii=False)
        print(f"[hotkeys] {key} → {wire}")
        if self.dry or self.session is None:
            return
        asyncio.run_coroutine_threadsafe(self.session.send(cmd, payload), self.loop)


def main() -> None:
    args = parse_args()
    keymap = default_map()
    if args.map:
        for k, v in json.loads(Path(args.map).read_text(encoding="utf-8")).items():
            keymap[k] = (v[0], v[1])
    try:
        from pynput import keyboard
    except ImportError as e:
        print(f"ERROR: pynput 未安装（{e}）", file=sys.stderr)
        raise SystemExit(2)

    app = HotkeyApp(args.control, keymap)
    app.start()
    print(f"[hotkeys] 就绪：{sorted(keymap)}；ESC×2(1s) 退出 → {args.control}")

    last_esc = 0.0
    hotkeys = keyboard.GlobalHotKeys(
        {k: (lambda kk: (lambda: app.fire(kk)))(k) for k in keymap})

    def on_release(key) -> None:
        nonlocal last_esc
        if key == keyboard.Key.esc:
            now = time.monotonic()
            if now - last_esc < 1.0:
                print("[hotkeys] ESC×2 → 退出")
                hotkeys.stop()
                os._exit(0)
            last_esc = now

    with hotkeys, keyboard.Listener(on_release=on_release) as listener:
        listener.join()


if __name__ == "__main__":
    main()
