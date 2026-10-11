"""DataPlaneLink —— client 侧 :9000 数据面链路（02 计划 DP-2）。

单条 WS 全双工；出站三队列 + 加权 drain + 令牌桶（§3.5/§3.7）：
  audio 全排空 → probe ≤8 → bulk（pose 帧/关键点/评分/控制）≤8
丢包策略：AUDIO 不丢（>64 块丢最旧记 fault）、PROBE 丢新（上限16）、
pose 帧类丢旧留新深度 2、SCORE_SUBMIT/SESSION/SYNC 不丢（上限 32）。
重连指数退避 1..30s；重连成功重发 SESSION_OPEN（flags bit0=1）。
所有 send 同步非阻塞（内部队列 + 专用 loop 线程）；音频 Opus 组包在 link 层（§4）。
"""

from __future__ import annotations

import asyncio
import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import websockets
from websockets.asyncio.client import ClientConnection

from common.codec.audio import OpusEncoder
from common.ratelimit.bucket import TokenBucket
from common.schema.messages import (
    PROTO_VER,
    FLAG_RECONNECT,
    FrameError,
    MsgType,
    Envelope,
    pack_audio_payload,
    pack_envelope,
    unpack_envelope,
    validate_meta,
)
from common.util.clock import MonoClock
from common.util.logging import get_logger

log = get_logger("dataplane.link")

_RECONNECT_MAX_S = 30.0
_AUDIO_QUEUE_CAP = 64
_PROBE_QUEUE_CAP = 16
_BULK_QUEUE_CAP = 32  # 不丢类上限
_POSE_DOWN_DEPTH = 2  # bulk 内 pose 帧类深度
_DRAIN_BULK = 8
_DRAIN_PROBE = 8

OnMessage = Callable[[Envelope], None]
OnProbeEcho = Callable[[int, int, int, bytes, float], None]
OnStatus = Callable[[str, str], None]  # (state: "connecting"|"up"|"down", detail)


@dataclass(slots=True)
class _Item:
    mtype: int
    ref: int
    meta: dict[str, Any]
    payload: bytes
    droppable: bool  # pose 帧类（丢旧留新）


class DataPlaneLink:
    """client → server 数据面链路。线程安全：send_* 任意线程；内部 loop 线程串行发送。"""

    def __init__(
        self,
        url: str,
        session_id: int,
        *,
        clock: MonoClock | None = None,
        bucket: TokenBucket | None = None,
        audio_codec: str = "opus-24k",
        applied_epoch_provider: Callable[[], int] | None = None,
        on_message: OnMessage | None = None,
        on_status: OnStatus | None = None,
    ) -> None:
        self.url = url
        self.session_id = session_id & 0xFFFFFFFF
        self.clock = clock or MonoClock()
        self.bucket = bucket  # None = 不整形（回环开发态；INJECT_WEAK_NET 由 03 执行器 set_rate）
        self.audio_codec = audio_codec
        self.applied_epoch_provider = applied_epoch_provider or (lambda: 0)
        self.on_message = on_message
        self.on_status = on_status
        self.on_probe_echo: OnProbeEcho | None = None

        self._audio_q: deque[_Item] = deque()
        self._probe_q: deque[_Item] = deque()
        self._bulk_q: deque[_Item] = deque()
        self._lock = threading.Lock()
        self._wake: asyncio.Event | None = None  # loop 线程内创建
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._seq = itertools.count(1)
        self._ws: ClientConnection | None = None

        # Opus 编码状态（句级：首个 AUDIO_UP 建，EOS 冲刷丢弃；pcm-256k 恒 None）
        self._opus_enc: OpusEncoder | None = None
        self._opus_sid: int | None = None

        self.stats: dict[str, int] = {
            "audio_sent": 0, "audio_dropped": 0, "audio_starved_faults": 0,
            "probe_sent": 0, "probe_dropped": 0,
            "bulk_sent": 0, "bulk_dropped": 0,
            "rx_frames": 0, "rx_errors": 0,
            "reconnects": 0, "token_waits": 0, "bytes_sent": 0,
        }
        self._state = "down"

    # ------------------------------------------------------------------ 生命周期

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, name="dataplane-link", daemon=True)
        self._thread.start()

    def close(self, timeout: float = 3.0) -> None:
        self._stop.set()
        loop = self._loop
        if loop is not None:
            try:
                loop.call_soon_threadsafe(self._schedule_close_ws)
            except RuntimeError:
                pass  # loop 已退出
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def state(self) -> str:
        return self._state

    # ------------------------------------------------------------------ 发送 API

    def send(self, mtype: int, ref: int = 0, meta: dict[str, Any] | None = None,
             payload: bytes = b"", *, droppable: bool = False) -> bool:
        """入队一条信封；被策略丢弃返回 False。meta 必填键缺失抛 FrameError（fail-fast）。"""
        meta = meta or {}
        validate_meta(mtype, meta)
        item = _Item(int(mtype), int(ref) & 0xFFFFFFFF, meta, payload, droppable)
        with self._lock:
            if mtype in (MsgType.AUDIO_UP, MsgType.AUDIO_EOS):
                if len(self._audio_q) >= _AUDIO_QUEUE_CAP:
                    self._audio_q.popleft()  # 丢最旧保时序（>6.4s 积压即故障态）
                    self.stats["audio_dropped"] += 1
                    self.stats["audio_starved_faults"] += 1
                self._audio_q.append(item)
            elif mtype == MsgType.PROBE_UP:
                if len(self._probe_q) >= _PROBE_QUEUE_CAP:
                    return False  # 丢新（探测弹性）
                self._probe_q.append(item)
            else:
                if droppable:
                    while self._bulk_droppable_count() >= _POSE_DOWN_DEPTH:
                        self._drop_oldest_droppable()
                elif self._bulk_nondrop_count() >= _BULK_QUEUE_CAP:
                    return False  # 控制类不丢，但超限拒绝（正常不会发生）
                self._bulk_q.append(item)
        self._wake_loop()
        return True

    def send_audio_up(self, ref: int, pcm_s16le: bytes, *, vad: str, pcm_ms: int = 100,
                      epoch: int | None = None, eos: bool = False) -> bool:
        """AUDIO_UP/EOS：opus-24k 在 link 层编码组包（5×20ms 合并发送）；pcm-256k 直通。

        eos=True：冲刷编码器残段（正常 100ms 对齐无残段），先发尾包（vad=tail）再发 EOS。
        """
        if eos:
            packets: list[bytes] = []
            if self.audio_codec.startswith("opus") and self._opus_enc is not None:
                packets = self._opus_enc.flush()
                self._opus_enc = None
                self._opus_sid = None
            ok = True
            if packets:
                ok = self._enqueue_audio(ref, packets, vad="tail", pcm_ms=0, epoch=epoch)
            return self.send(MsgType.AUDIO_EOS, ref=ref, meta={"flush_ms": 200}) and ok
        if self.audio_codec.startswith("opus"):
            if self._opus_enc is None or self._opus_sid != ref:
                self._opus_enc = OpusEncoder()
                self._opus_sid = ref
            packets = self._opus_enc.encode(pcm_s16le)
        else:
            packets = [pcm_s16le]
        return self._enqueue_audio(ref, packets, vad=vad, pcm_ms=pcm_ms, epoch=epoch)

    def _enqueue_audio(self, ref: int, packets: list[bytes], *, vad: str,
                       pcm_ms: int, epoch: int | None) -> bool:
        if not packets:
            return True
        if self.audio_codec.startswith("opus"):
            payload = pack_audio_payload(packets)
        else:
            payload = b"".join(packets)
        meta: dict[str, Any] = {"codec": self.audio_codec, "pcm_ms": pcm_ms, "vad": vad}
        if epoch is not None:
            meta["epoch"] = epoch
        return self.send(MsgType.AUDIO_UP, ref=ref, meta=meta, payload=payload)

    def send_probe(self, probe_id: int, idx: int, of: int, payload: bytes) -> bool:
        return self.send(MsgType.PROBE_UP, ref=probe_id,
                         meta={"probe_id": probe_id, "idx": idx, "of": of}, payload=payload)

    def queue_depth(self) -> tuple[int, int]:
        """(audio_q, bulk_q) 未发送条数——BacklogSampler 消费。"""
        with self._lock:
            return len(self._audio_q), len(self._bulk_q)

    def queue_depth_detailed(self) -> dict[str, int]:
        with self._lock:
            return {"audio": len(self._audio_q), "probe": len(self._probe_q),
                    "bulk": len(self._bulk_q)}

    # ------------------------------------------------------------------ 队列策略内部

    def _bulk_droppable_count(self) -> int:
        return sum(1 for it in self._bulk_q if it.droppable)

    def _bulk_nondrop_count(self) -> int:
        return sum(1 for it in self._bulk_q if not it.droppable)

    def _drop_oldest_droppable(self) -> None:
        for it in self._bulk_q:
            if it.droppable:
                self._bulk_q.remove(it)
                self.stats["bulk_dropped"] += 1
                return

    def _wake_loop(self) -> None:
        loop = self._loop
        ev = self._wake
        if loop is not None and ev is not None:
            loop.call_soon_threadsafe(ev.set)

    # ------------------------------------------------------------------ loop 线程

    def _run_loop(self) -> None:
        asyncio.run(self._main())

    def _sleep_backoff(self, total_s: float) -> None:
        deadline = total_s
        while deadline > 0 and not self._stop.is_set():
            time.sleep(min(0.1, deadline))
            deadline -= 0.1

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        backoff = 1.0
        first = True
        while not self._stop.is_set():
            try:
                self._set_state("connecting", self.url)
                async with websockets.connect(
                    self.url,
                    compression=None,
                    max_size=None,
                    ping_interval=10,
                    ping_timeout=3,
                ) as ws:
                    self._ws = ws
                    self._seq = itertools.count(1)
                    reconnect = not first
                    if reconnect:
                        self.stats["reconnects"] += 1
                    await self._send_envelope(
                        ws, MsgType.SESSION_OPEN, 0,
                        {"proto": PROTO_VER,
                         "applied_epoch": self.applied_epoch_provider(),
                         "wall_ts_ms": self.clock.wall_ms()},
                        b"", flags=FLAG_RECONNECT if reconnect else 0)
                    first = False
                    backoff = 1.0
                    self._set_state("up", self.url)
                    rx_task = asyncio.create_task(self._rx_loop(ws))
                    try:
                        await self._tx_loop(ws)
                    finally:
                        rx_task.cancel()
                        try:
                            await rx_task
                        except (asyncio.CancelledError, Exception):  # noqa: BLE001
                            pass
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - 连接失败/中断 → 退避重连
                self._set_state("down", f"{type(e).__name__}: {e}")
            self._ws = None
            if self._stop.is_set():
                break
            self._sleep_backoff(backoff)
            backoff = min(backoff * 2, _RECONNECT_MAX_S)

    async def _rx_loop(self, ws: ClientConnection) -> None:
        async for raw in ws:
            self.stats["rx_frames"] += 1
            try:
                env = unpack_envelope(raw)
            except FrameError:
                self.stats["rx_errors"] += 1
                continue
            if env.type == MsgType.PROBE_ECHO and self.on_probe_echo is not None:
                m = env.meta
                self.on_probe_echo(int(m.get("probe_id", env.ref)), int(m.get("idx", 0)),
                                   int(m.get("of", 0)), env.payload, self.clock.now_ms())
            if self.on_message is not None:
                try:
                    self.on_message(env)
                except Exception:  # noqa: BLE001
                    self.stats["rx_errors"] += 1
                    log.exception("on_message handler failed")

    async def _tx_loop(self, ws: ClientConnection) -> None:
        while not self._stop.is_set():
            await self._drain(ws)
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=0.005)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()

    async def _drain(self, ws: ClientConnection) -> None:
        # ① audio 全排空（桶不足 → 放回队首下个 tick 再试，不丢）
        while True:
            item = self._pop_audio()
            if item is None:
                break
            if not await self._send_item(ws, item, wait_for_bucket=True):
                break
        # ② probe ≤8（桶不足丢新）
        for _ in range(_DRAIN_PROBE):
            item = self._pop_probe()
            if item is None:
                break
            await self._send_item(ws, item, drop_on_bucket=True)
        # ③ bulk ≤8（pose 桶不足丢该帧；控制类等待放回）
        for _ in range(_DRAIN_BULK):
            item = self._peek_bulk()
            if item is None:
                break
            sent = await self._send_item(ws, item, drop_on_bucket=item.droppable,
                                         wait_for_bucket=not item.droppable)
            if sent:
                self._pop_bulk(item)

    def _pop_audio(self) -> _Item | None:
        with self._lock:
            return self._audio_q.popleft() if self._audio_q else None

    def _pop_probe(self) -> _Item | None:
        with self._lock:
            return self._probe_q.popleft() if self._probe_q else None

    def _peek_bulk(self) -> _Item | None:
        with self._lock:
            return self._bulk_q[0] if self._bulk_q else None

    def _pop_bulk(self, item: _Item) -> None:
        with self._lock:
            try:
                self._bulk_q.remove(item)
            except ValueError:
                pass

    def _requeue_front(self, item: _Item) -> None:
        with self._lock:
            if item.mtype in (MsgType.AUDIO_UP, MsgType.AUDIO_EOS):
                self._audio_q.appendleft(item)
            else:
                self._bulk_q.appendleft(item)

    async def _send_item(self, ws: ClientConnection, item: _Item, *,
                         drop_on_bucket: bool = False,
                         wait_for_bucket: bool = False) -> bool:
        if self.bucket is not None:
            nbytes = 32 + len(str(item.meta).encode("utf-8")) + len(item.payload)
            if self.bucket.acquire_wait(nbytes) > 0:
                if drop_on_bucket:
                    key = "probe_dropped" if item.mtype == MsgType.PROBE_UP else "bulk_dropped"
                    self.stats[key] += 1
                    return False
                if not wait_for_bucket:
                    return False
                self.stats["token_waits"] += 1
                await asyncio.sleep(0.05)
                if self.bucket.acquire_wait(nbytes) > 0:
                    self._requeue_front(item)  # 放回队首，下个 tick 再试
                    return False
        await self._send_envelope(ws, item.mtype, item.ref, item.meta, item.payload)
        if item.mtype in (MsgType.AUDIO_UP, MsgType.AUDIO_EOS):
            self.stats["audio_sent"] += 1
        elif item.mtype == MsgType.PROBE_UP:
            self.stats["probe_sent"] += 1
        else:
            self.stats["bulk_sent"] += 1
        return True

    async def _send_envelope(self, ws: ClientConnection, mtype: int, ref: int,
                             meta: dict[str, Any], payload: bytes, *, flags: int = 0) -> None:
        buf = pack_envelope(mtype, session_id=self.session_id, ref=ref,
                            seq=next(self._seq), ts_ms=self.clock.now_ms(),
                            meta=meta, payload=payload, flags=flags)
        self.stats["bytes_sent"] += len(buf)
        await ws.send(buf)

    def _schedule_close_ws(self) -> None:
        if self._ws is not None:
            asyncio.ensure_future(self._ws.close())

    def _set_state(self, state: str, detail: str) -> None:
        self._state = state
        if self.on_status is not None:
            try:
                self.on_status(state, detail)
            except Exception:  # noqa: BLE001
                pass
