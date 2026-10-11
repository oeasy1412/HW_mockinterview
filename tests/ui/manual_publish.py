"""DP-5 验收脚本：UiEventBus/UIServer 冒烟 + 浏览器演示事件源。

--selfcheck（自动验收）：
  起 UIServer（127.0.0.1，默认 :8800，可 --port 换）→ WS 客户端连 /ws →
  publish 5 类 JSON 事件各 1 条 + publish_binary(0x01, 528B 假骨架) +
  publish_binary(0x02, 最小 JPEG) → 客户端断言字段齐/帧长 529/kind 正确 →
  打印收到清单 → exit 0。另打印 netstat 监听行（应仅 127.0.0.1）。

浏览器人工验收（无参默认，demo 循环发布模拟事件流）：
  1. 运行：.venv/Scripts/python.exe tests/ui/manual_publish.py      （Ctrl+C 退出）
     （B3-04：原 publish_test.py 命中 pytest *_test.py 收集模式，改名脱收集——
      人工验收/演示脚本，非 pytest 用例）
  2. 浏览器打开 http://127.0.0.1:8800
  3. 字幕条：partial 灰字逐字出现 → final 变白；新句淡入
  4. 徽章：L1/L2 每 8s 轮换（L1=pose 远程、L2=pose 本地），骨架颜色 青/橙 跟随
  5. 横幅：action 每 12s 弹出一种，5s 自动消隐；10s 内同 code 不重复
  6. 骨架 canvas 30fps 正弦动画 + 缩略图 15fps 渐变滚动（叠加在骨架之下）
  7. 顶部状态点 server=up / link 每 15s 在 ok/limited 间切换；metric 迷你仪表 1Hz
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import numpy as np
from websockets.asyncio.client import connect

from client.ui.server import KIND_SKELETON, KIND_THUMBNAIL, UiEventBus, UIServer
from common.codec.jpeg import encode_jpeg

SKELETON_PAYLOAD_BYTES = 528  # 33×4 float32 LE


# ===== 自检素材 =====

def fake_skeleton_528() -> bytes:
    """假骨架：33×4 float32 LE，可见度 0.9（JS 端 mean>0.5 应显示）。"""
    pts = np.zeros((33, 4), dtype="<f4")
    pts[:, 0] = np.linspace(0.2, 0.8, 33)  # x 递增可辨识
    pts[:, 1] = 0.5
    pts[:, 3] = 0.9
    out = pts.tobytes()
    assert len(out) == SKELETON_PAYLOAD_BYTES
    return out


def minimal_jpeg() -> bytes:
    """8×8 渐变最小 JPEG（走真实 encode_jpeg 路径）。"""
    grad = np.linspace(0, 255, 64, dtype=np.uint8).reshape(8, 8)
    frame = np.stack([grad, grad // 2, 255 - grad], axis=-1)  # BGR
    data = encode_jpeg(frame, quality=70)
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    return data


def sample_events() -> list[dict]:
    now = time.time()
    return [
        {"type": "subtitle", "sentence_id": 1, "text": "你好，面试官。", "final": False, "ts": now},
        {"type": "placement", "epoch": 1, "tier": "L1",
         "branches": {"pose": {"backend": "local", "tier": "c1"},
                      "asr": {"backend": "remote", "tier": "paraformer-large-int8"},
                      "score": {"backend": "local", "tier": "rubric"}},
         "reason": "selfcheck"},
        {"type": "action", "code": "look_at_camera", "text": "请目视摄像头", "ts": now},
        {"type": "status", "server": "up", "link": "ok"},
        {"type": "metric", "pose_fps": 24.9, "pose_infer_ms": 23.8, "asr_rtf": 0.071,
         "score_infer_ms": 4.2, "e2e_pose_ms": 41.3},
    ]


REQUIRED_FIELDS: dict[str, set[str]] = {
    "subtitle": {"sentence_id", "text", "final", "ts"},
    "placement": {"epoch", "tier", "branches", "reason"},
    "action": {"code", "text", "ts"},
    "status": {"server", "link"},
    "metric": {"pose_fps", "pose_infer_ms", "asr_rtf", "score_infer_ms", "e2e_pose_ms"},
}
EXPECTED_TYPE_ORDER = ["subtitle", "placement", "action", "status", "metric"]


def print_netstat(port: int) -> None:
    """尽力而为打印该端口监听行（应仅 127.0.0.1）；系统命令不可用不影响验收。"""
    try:
        out = subprocess.run(
            ["netstat", "-ano", "-p", "tcp"],
            capture_output=True, timeout=8, encoding="utf-8", errors="replace",
        ).stdout
    except Exception as e:  # noqa: BLE001 —— 非 Windows/无 netstat 时跳过
        print(f"  (netstat 不可用，跳过：{e})")
        return
    for ln in out.splitlines():
        if f":{port} " in ln and "LISTENING" in ln.upper():
            print(f"  netstat | {ln.strip()}")


async def selfcheck(port: int) -> int:
    # 1) 绑定断言：非 127.0.0.1 必须拒启
    try:
        UIServer(UiEventBus(), host="0.0.0.0", port=0)
    except ValueError:
        print("[ok] host!=127.0.0.1 拒启断言生效")
    else:
        print("[fail] host 断言未生效：0.0.0.0 未被拒绝")
        return 1

    # 2) 起服务
    bus = UiEventBus()
    ui = UIServer(bus, port=port)
    await ui.serve()
    print(f"[ok] UIServer listening 127.0.0.1:{ui.port}")
    print_netstat(ui.port)

    # 3) WS 客户端收帧
    received: list[str | bytes] = []
    try:
        async with connect(f"ws://127.0.0.1:{ui.port}/ws", max_size=None) as ws:
            for evt in sample_events():
                bus.publish(evt)
            bus.publish_binary(KIND_SKELETON, fake_skeleton_528())
            bus.publish_binary(KIND_THUMBNAIL, minimal_jpeg())
            for _ in range(7):
                received.append(await asyncio.wait_for(ws.recv(), timeout=5.0))
    finally:
        await ui.stop()
    await asyncio.sleep(0.2)  # handler 退订余量

    # 4) 断言
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        if not cond:
            ok = False
            print(f"[fail] {msg}")

    texts = [f for f in received if isinstance(f, str)]
    bins = [f for f in received if isinstance(f, bytes)]
    check(len(texts) == 5, f"JSON 帧数 {len(texts)} != 5")
    check(len(bins) == 2, f"二进制帧数 {len(bins)} != 2")
    if ok:
        events = [json.loads(f) for f in texts]
        check([e["type"] for e in events] == EXPECTED_TYPE_ORDER,
              f"事件类型序 {[e['type'] for e in events]} != {EXPECTED_TYPE_ORDER}")
        for e in events:
            missing = REQUIRED_FIELDS[e["type"]] - set(e)
            check(not missing, f"{e['type']} 缺字段 {sorted(missing)}")
        br = events[1]["branches"]
        for name in ("pose", "asr", "score"):
            check(name in br and "backend" in br.get(name, {}) and "tier" in br.get(name, {}),
                  f"placement.branches.{name} 字段不齐")
        check(len(bins[0]) == 529 and bins[0][0] == KIND_SKELETON,
              f"骨架帧 len={len(bins[0])} kind=0x{bins[0][0]:02x} != 529/0x01")
        check(len(bins[1]) > 1 and bins[1][0] == KIND_THUMBNAIL and bins[1][1:3] == b"\xff\xd8",
              f"缩略图帧 kind=0x{bins[1][0]:02x} 非 JPEG SOI")
    check(bus.subscriber_count == 0, f"断开后残留订阅 {bus.subscriber_count}")
    if not ok:
        return 1

    # 5) 收到清单
    print("\n== 收到清单 ==")
    for i, frame in enumerate(received):
        if isinstance(frame, str):
            e = json.loads(frame)
            print(f"  [{i}] text type={e['type']:<9} keys={sorted(e)}")
        else:
            print(f"  [{i}] bin  kind=0x{frame[0]:02x} len={len(frame)}")
    print("\nselfcheck PASS")
    return 0


# ===== demo 事件流（浏览器人工验收）=====

_SENTENCES = [
    "我认为这个方案的瓶颈主要在上行带宽。",
    "如果换成关键点上行，码率可以降一个数量级。",
    "评分维度我更看重回答的结构完整性。",
]
_ACTIONS = [
    ("look_at_camera", "请目视摄像头"),
    ("speak_up", "请大声一点"),
    ("face_in_frame", "请保持在画面中央"),
]


def _base_pose() -> np.ndarray:
    """33 点站姿基线（归一化坐标，近 mediapipe 拓扑摆位）。"""
    xy = {
        0: (.500, .07), 1: (.485, .05), 2: (.480, .07), 3: (.475, .09), 7: (.460, .11),
        4: (.515, .05), 5: (.520, .07), 6: (.525, .09), 8: (.540, .11),
        9: (.487, .115), 10: (.513, .115),
        11: (.420, .20), 12: (.580, .20), 13: (.390, .32), 14: (.610, .32),
        15: (.370, .43), 16: (.630, .43),
        17: (.365, .47), 18: (.375, .47), 19: (.382, .49),
        20: (.635, .47), 21: (.625, .47), 22: (.618, .49),
        23: (.440, .55), 24: (.560, .55),
        25: (.430, .72), 26: (.570, .72),
        27: (.425, .88), 28: (.575, .88),
        29: (.400, .92), 30: (.600, .92),
        31: (.390, .97), 32: (.610, .97),
    }
    p = np.zeros((33, 4), dtype="<f4")
    p[:, 3] = 0.9
    for i, (x, y) in xy.items():
        p[i, 0], p[i, 1] = x, y
    return p


_BASE = _base_pose()
_THUMB_H, _THUMB_W = 240, 320  # 缩略图档位（计划：320×240@15fps q60）


def _pose_bytes(t: float) -> bytes:
    p = _BASE.copy()
    sway = 0.04 * math.sin(2 * math.pi * 0.4 * t)
    p[:, 0] += sway + 0.01 * np.sin(t * 2.4 + np.arange(33))
    p[:, 1] = np.clip(p[:, 1] + 0.012 * math.sin(2 * math.pi * 0.8 * t), 0.01, 0.99)
    return p.tobytes()


def _gradient_bgr(step: int) -> np.ndarray:
    xx = np.arange(_THUMB_W, dtype=np.uint16)[None, :]
    yy = np.arange(_THUMB_H, dtype=np.uint16)[:, None]
    b = ((xx + yy + step * 6) % 256).astype(np.uint8)
    g = ((xx * 3 + yy + step * 4) % 256).astype(np.uint8)
    r = ((yy * 5 + xx + step * 2) % 256).astype(np.uint8)
    return np.stack([b, g, r], axis=-1)


async def _subtitle_stream(bus: UiEventBus) -> None:
    sid = 0
    while True:
        sid += 1
        text = _SENTENCES[sid % len(_SENTENCES)]
        for n in range(1, len(text) + 1):  # 逐字 partial
            bus.publish({"type": "subtitle", "sentence_id": sid, "text": text[:n], "final": False, "ts": time.time()})
            await asyncio.sleep(0.09)
        bus.publish({"type": "subtitle", "sentence_id": sid, "text": text, "final": True, "ts": time.time()})
        await asyncio.sleep(1.4)


async def _placement_stream(bus: UiEventBus) -> None:
    epoch = 0
    variants = [
        ("L1", {"pose": ("remote", "c1"), "asr": ("remote", "paraformer-large-int8"),
                "score": ("local", "rubric")}, "弱网上行 → pose 迁移远程"),
        ("L2", {"pose": ("local", "c1"), "asr": ("remote", "paraformer-large-int8"),
                "score": ("local", "rubric")}, "上行恢复 → pose 迁回本地"),
    ]
    while True:
        tier, br, reason = variants[epoch % 2]
        bus.publish({"type": "placement", "epoch": epoch + 1, "tier": tier,
                     "branches": {k: {"backend": b, "tier": t} for k, (b, t) in br.items()},
                     "reason": reason})
        epoch += 1
        await asyncio.sleep(8)


async def _action_stream(bus: UiEventBus) -> None:
    i = 0
    await asyncio.sleep(6)
    while True:
        code, text = _ACTIONS[i % len(_ACTIONS)]
        bus.publish({"type": "action", "code": code, "text": text, "ts": time.time()})
        i += 1
        await asyncio.sleep(12)


async def _skeleton_stream(bus: UiEventBus) -> None:
    t0 = time.perf_counter()
    while True:
        bus.publish_binary(KIND_SKELETON, _pose_bytes(time.perf_counter() - t0))
        await asyncio.sleep(1 / 30)


async def _thumbnail_stream(bus: UiEventBus) -> None:
    step = 0
    while True:
        bus.publish_binary(KIND_THUMBNAIL, encode_jpeg(_gradient_bgr(step), quality=60))
        step += 1
        await asyncio.sleep(1 / 15)


async def _status_metric_stream(bus: UiEventBus) -> None:
    rng = random.Random(7)
    link = "ok"
    bus.publish({"type": "status", "server": "up", "link": link})
    i = 0
    while True:
        bus.publish({"type": "metric",
                     "pose_fps": round(24 + rng.uniform(-1.5, 1.5), 1),
                     "pose_infer_ms": round(22 + rng.uniform(-3, 3), 1),
                     "asr_rtf": round(0.071 + rng.uniform(-0.008, 0.008), 3),
                     "score_infer_ms": round(4.2 + rng.uniform(-1, 1), 1),
                     "e2e_pose_ms": round(41 + rng.uniform(-6, 6), 1)})
        i += 1
        if i % 15 == 0:
            link = "limited" if link == "ok" else "ok"
            bus.publish({"type": "status", "server": "up", "link": link})
        await asyncio.sleep(1)


async def demo(port: int) -> None:
    bus = UiEventBus()
    ui = UIServer(bus, port=port)
    await ui.serve()
    print(f"面试者 UI 演示：http://127.0.0.1:{ui.port}   （Ctrl+C 退出）")
    streams = [
        _subtitle_stream(bus),
        _placement_stream(bus),
        _action_stream(bus),
        _skeleton_stream(bus),
        _thumbnail_stream(bus),
        _status_metric_stream(bus),
    ]
    tasks = [asyncio.create_task(coro) for coro in streams]
    try:
        await asyncio.Event().wait()  # 挂起至 Ctrl+C 取消
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        with contextlib.suppress(Exception):
            await ui.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="DP-5 面试者 UI 冒烟/演示（详见文件头）")
    ap.add_argument("--selfcheck", action="store_true", help="自动验收：断言事件/二进制帧后 exit 0")
    ap.add_argument("--port", type=int, default=8800, help="监听端口（默认 8800）")
    args = ap.parse_args()
    try:
        if args.selfcheck:
            return asyncio.run(selfcheck(args.port))
        asyncio.run(demo(args.port))
        return 0
    except KeyboardInterrupt:
        print("\n[demo] Ctrl+C 退出")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
