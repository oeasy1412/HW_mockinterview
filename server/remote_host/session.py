"""DataSession —— 单会话状态机：分发表、下行序号、register_handler 外部挂载点。
handle() 由事件循环串行调用（无锁）；send() 可从 host worker 线程调用（经 DownlinkGate）。
"""

from __future__ import annotations

import itertools
import threading
from typing import Any, Callable

from common.schema.messages import (
    FrameError,
    MsgType,
    Envelope,
    pack_envelope,
    validate_meta,
)
from common.util.clock import MonoClock
from common.util.logging import get_logger

log = get_logger("dataplane.session")

#: 控制面外部挂载：cb(meta, payload, rx_mono_ms)
Handler = Callable[[dict[str, Any], bytes, float], None]
SendFn = Callable[[int, int, dict[str, Any], bytes], None]


class DataSession:
    """一个 session_id 的全部服务端状态。"""

    def __init__(self, session_id: int, send_fn: SendFn, clock: MonoClock | None = None) -> None:
        self.session_id = session_id
        self._send_fn = send_fn
        self.clock = clock or MonoClock()
        self.epoch_seen = 0
        self._seq = itertools.count(1)
        self._handlers: dict[int, Handler] = {}
        self._lock = threading.Lock()
        self._tap: Callable[[int, bytes], None] | None = None  # 下行观测 tap（set_downstream_tap）

        self.stats: dict[str, int] = {
            "rx_total": 0, "rx_unknown": 0, "epoch_mismatch": 0,
            "stale_audio": 0, "stale_pose": 0, "sent": 0, "tx_dropped": 0,
        }
        for t in MsgType:
            self.stats[f"rx_0x{t.value:02x}"] = 0

        # 三 host 由 gateway 在握手里装配
        self.pose: Any = None
        self.asr: Any = None
        self.score: Any = None

    # ------------------------------------------------------------------ 注册

    def register_handler(self, msg_type: int, cb: Handler) -> None:
        """外部挂载点（如 BWProber 注册 0x50 tap）；注册后内置回声让位给外部实现。"""
        with self._lock:
            self._handlers[int(msg_type) & 0xFF] = cb

    def unregister_handler(self, msg_type: int) -> None:
        with self._lock:
            self._handlers.pop(int(msg_type) & 0xFF, None)

    def set_downstream_tap(self, tap: Callable[[int, bytes], None] | None) -> None:
        """下行 tap 挂载点：send 序列化后、交付传输层前回调（观测面，异常由 tap 自担）。"""
        self._tap = tap

    # ------------------------------------------------------------------ 上行分发

    def handle(self, env: Envelope, rx_mono_ms: float) -> None:
        self.stats["rx_total"] += 1
        key = f"rx_0x{env.type:02x}"
        if key in self.stats:
            self.stats[key] += 1
        else:
            self.stats["rx_unknown"] += 1

        # epoch 观察：以自身为准继续服务，仅计数告警（数据面不仲裁 epoch）
        m_epoch = env.meta.get("epoch")
        if isinstance(m_epoch, int) and m_epoch and m_epoch != self.epoch_seen:
            if self.epoch_seen and m_epoch < self.epoch_seen:
                self.stats["epoch_mismatch"] += 1
                log.debug("session %s epoch regression %s<%s (counted, serving on)",
                          self.session_id, m_epoch, self.epoch_seen)
            self.epoch_seen = max(self.epoch_seen, m_epoch)

        t = env.type
        if t == MsgType.POSE_FRAME_UP:
            self.pose.handle_frame(env, rx_mono_ms)
        elif t == MsgType.POSE_KPTS_UP:
            self.pose.handle_kpts_up(env, rx_mono_ms)  # 本地档关键点上行：观测记录
        elif t == MsgType.POSE_SYNC:
            self.pose.handle_sync(env)
        elif t == MsgType.AUDIO_UP:
            self.asr.handle_audio(env, rx_mono_ms)
        elif t == MsgType.AUDIO_EOS:
            self.asr.handle_eos(env, rx_mono_ms)
        elif t == MsgType.SCORE_SUBMIT_UP:
            self.score.handle_submit(env, rx_mono_ms)
        elif t == MsgType.SCORE_RECORD_UP:
            pass  # 本地评分镜像，实验留痕，仅计数
        elif t == MsgType.PROBE_UP:
            with self._lock:
                cb = self._handlers.get(MsgType.PROBE_UP)
            if cb is not None:
                cb(env.meta, env.payload, rx_mono_ms)  # BWProber 自己回声
            else:
                self.send(MsgType.PROBE_ECHO, ref=env.ref, meta=dict(env.meta), payload=env.payload)
        else:
            with self._lock:
                cb = self._handlers.get(t)
            if cb is not None:
                cb(env.meta, env.payload, rx_mono_ms)
            else:
                self.stats["rx_unknown"] += 1  # 未知 type：整帧已按长度消费，仅计数

    # ------------------------------------------------------------------ 下行

    def send(self, mtype: int, ref: int, meta: dict[str, Any], payload: bytes = b"") -> None:
        """线程安全（host worker 调用）；序号/时间戳在此统一盖。"""
        validate_meta(mtype, meta)
        buf = pack_envelope(mtype, session_id=self.session_id, ref=ref & 0xFFFFFFFF,
                            seq=next(self._seq), ts_ms=self.clock.now_ms(),
                            meta=meta, payload=payload)
        self.stats["sent"] += 1
        if self._tap is not None:
            self._tap(mtype, buf)
        self._send_fn(mtype, buf)

    def send_error(self, code: str, detail: str) -> None:
        try:
            self.send(MsgType.ERROR_DOWN, 0, {"code": code, "detail": detail}, detail.encode("utf-8"))
        except FrameError:
            pass

    def send_drop_notice(self, of_type: int, from_seq: int, to_seq: int, reason: str) -> None:
        self.send(MsgType.DROP_NOTICE_DOWN, from_seq & 0xFFFFFFFF,
                  {"of_type": int(of_type), "from_seq": int(from_seq),
                   "to_seq": int(to_seq), "reason": reason})

    # ------------------------------------------------------------------ 生命周期

    def close(self) -> None:
        for h in (self.pose, self.asr, self.score):
            if h is not None:
                try:
                    h.stop()
                except Exception:  # noqa: BLE001
                    log.exception("host stop failed")
