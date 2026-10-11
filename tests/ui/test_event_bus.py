"""B2-05 验收：UiEventBus 跨线程 publish 桥（call_soon_threadsafe）+ 满队列丢最旧。

修复前：worker 线程直投 asyncio.Queue——put_nowait 经外线程 set_result 唤醒等待方，
不写 loop self-pipe，loop 在 poll 中等待时消费端滞留到外部事件才醒（丢唤醒）；
本组用例消费者先挂起（loop 入 poll）再收并发写入，限时送达断言在修复前超时红、
修复后毫秒级绿。
"""

from __future__ import annotations

import asyncio
import json
import threading
import time

from client.ui.server import UiEventBus


async def _prime(bus: UiEventBus, q: asyncio.Queue) -> None:
    """loop 线程先发布一帧：钉死所属 loop（生产首发布形态：ticker/status 在 loop）。"""
    bus.publish({"t": "status", "state": "up"})
    await q.get()


async def test_cross_thread_publish_delivers_via_loop() -> None:
    """消费者先挂起等待，worker 线程 publish → call_soon_threadsafe 限时送达。"""
    bus = UiEventBus()
    q = bus.subscribe()
    await _prime(bus, q)

    started = threading.Event()
    t0 = time.monotonic()

    def worker() -> None:
        started.set()
        bus.publish({"t": "subtitle", "text": "hello"})
        bus.publish_binary(0x01, b"\x00" * 8)  # 二进制入口同走桥

    th = threading.Thread(target=worker)
    th.start()
    frame = await asyncio.wait_for(q.get(), timeout=2.0)
    bin_frame = await asyncio.wait_for(q.get(), timeout=2.0)
    th.join()
    assert started.is_set()
    assert time.monotonic() - t0 < 2.0
    assert "subtitle" in frame
    assert bin_frame[0] == 0x01 and len(bin_frame) == 9


async def test_cross_thread_publish_goes_through_loop_bridge() -> None:
    """桥接语义的可观测差异：worker 返回（帧已交给 loop 就绪队列）而 loop 尚未
    转身时，帧必须尚未入订阅队列；loop 转身后送达。若有人改回跨线程直投
    （asyncio 线程不安全），本用例在 join 后立即红。"""
    bus = UiEventBus()
    q = bus.subscribe()
    await _prime(bus, q)

    def worker() -> None:
        bus.publish({"t": "metric", "v": 1})

    th = threading.Thread(target=worker)
    th.start()
    th.join()  # worker 已返回：帧已 call_soon_threadsafe 进 loop._ready
    assert q.empty()  # 桥接：未回 loop 前不入队（直投语义此断言红）
    frame = await asyncio.wait_for(q.get(), timeout=2.0)
    assert "metric" in frame


async def test_cross_thread_concurrent_writers_no_lost_wakeup() -> None:
    """真线程并发写入不丢唤醒：4 线程 × 16 帧并发 publish，64 帧（恰满队列）
    全数送达、无丢失无重复；loop 在 poll 中等待，唤醒必须经桥送达。"""
    bus = UiEventBus()
    q = bus.subscribe()
    await _prime(bus, q)

    async def consume(n: int) -> list[str | bytes]:
        out: list[str | bytes] = []
        for _ in range(n):
            out.append(await asyncio.wait_for(q.get(), timeout=2.0))
        return out

    consumer = asyncio.ensure_future(consume(64))
    await asyncio.sleep(0.05)  # 让消费者先挂到 q.get()（loop 入 poll）

    def worker(k: int) -> None:
        for i in range(16):
            bus.publish({"t": "metric", "seq": k * 16 + i})

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    frames = await consumer  # 先收帧再 join：等待期 loop 停在 poll
    for t in threads:
        t.join()
    assert time.monotonic() - t0 < 2.0
    assert len(frames) == 64
    seqs = sorted(json.loads(f)["seq"] for f in frames)
    assert seqs == list(range(64))  # 无丢失无重复
    assert q.empty()  # 无滞留：每帧都唤醒了 loop 侧消费


async def test_loop_thread_publish_stays_direct() -> None:
    """loop 线程 publish 走快路径：直投队列立即可取（不经 call_soon 排队）。"""
    bus = UiEventBus()
    q = bus.subscribe()
    bus.publish({"t": "placement", "epoch": 1})
    assert q.qsize() == 1
    assert "placement" in q.get_nowait()


async def test_full_queue_drops_oldest_keeps_newest() -> None:
    """64 帧满：丢最旧保最新语义保持在 _offer 内（桥接不改变该语义）。"""
    bus = UiEventBus()
    q = bus.subscribe()
    for i in range(70):
        bus.publish({"t": "metric", "seq": i})
    assert q.qsize() == 64
    first = json.loads(q.get_nowait())
    assert first["seq"] == 6  # 最旧 0-5 被丢
    last = first
    while not q.empty():
        last = json.loads(q.get_nowait())
    assert last["seq"] == 69  # 保最新
