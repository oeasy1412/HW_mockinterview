"""AsrHost —— server 语音支路：每句一流 + 0x22/0x23/0x24 回流 + 双模型常驻指针切换。

句生命周期：首个 AUDIO_UP 建 0x22/流；AUDIO_EOS 冲刷 0x24。ref 小于当前句 → 丢弃+计数。
模型切换：apply 换指针；当前句继续用旧引擎（句首绑定），新句自然用新模型（句边界生效）。
Opus：不做 host 级解码——AudioChunk(codec="opus", payload=0x20 原始组包) 直送引擎
（common/codec OpusDecoder 单发限制 + 预置延迟见 common/engines/asr_engine._payload_f32）。
"""

from __future__ import annotations

import threading
import time
from typing import Any

from common.backends.types import AudioChunk
from common.schema.messages import MsgType, Envelope
from common.util.clock import MonoClock
from common.util.logging import get_logger

log = get_logger("dataplane.asr_host")


class AsrHost:
    def __init__(self, pools: Any, send: Any, clock: MonoClock | None = None) -> None:
        self.pools = pools
        self._send = send
        self.clock = clock or MonoClock()
        self.tier = "paraformer-large-int8"
        self._engine = pools.asr.get(self.tier) or next(iter(pools.asr.values()))
        self._lock = threading.Lock()  # 保护句状态（gateway 线程串行调用；防御性）
        self._current_ref: int | None = None
        self._sentence_engine: Any = None
        self._last_text = ""
        self.stats = {"sentences": 0, "partials": 0, "finals": 0, "stale": 0, "empty_final": 0}

    # ------------------------------------------------------------------ 上行入口

    def handle_audio(self, env: Envelope, rx_mono_ms: float) -> None:
        ref = env.ref
        with self._lock:
            if self._current_ref is not None and ref < self._current_ref:
                self.stats["stale"] += 1  # 旧句迟到块：丢弃
                return
            if ref != self._current_ref:
                # 新句：此刻绑定当前 tier 的引擎（句边界生效的切换语义）
                eng = self._engine
                t0 = time.perf_counter()
                eng.open_sentence()
                warmup_ms = round((time.perf_counter() - t0) * 1000
                                  + self.pools.asr_warm_ms.get(self.tier, 0.0), 3)
                self._current_ref = ref
                self._sentence_engine = eng
                self._last_text = ""
                self.stats["sentences"] += 1
                self._send(MsgType.ASR_READY_DOWN, ref,
                           {"engine": self.tier, "warmup_ms": warmup_ms})
            codec = str(env.meta.get("codec", "opus-24k"))
            chunk = AudioChunk(ts_ms=env.ts_ms, seq=0, payload=env.payload,
                               codec="opus" if codec.startswith("opus") else "pcm",
                               pcm_ms=float(env.meta.get("pcm_ms", 100)), sample_rate=16000)
            t0 = time.perf_counter()
            outs = self._sentence_engine.transcribe(chunk)
            infer_ms = (time.perf_counter() - t0) * 1000
            for t in outs:
                if t.text != self._last_text:
                    self._last_text = t.text
                    self.stats["partials"] += 1
                    self._send(MsgType.ASR_PARTIAL_DOWN, ref,
                               {"engine": self.tier, "infer_ms": round(infer_ms, 3)},
                               t.text.encode("utf-8"))

    def handle_eos(self, env: Envelope, rx_mono_ms: float) -> None:
        with self._lock:
            if self._current_ref is None or env.ref != self._current_ref:
                self.stats["stale"] += 1
                return
            t0 = time.perf_counter()
            final = self._sentence_engine.close_sentence()
            infer_ms = (time.perf_counter() - t0) * 1000
            rtf_ms = getattr(self._sentence_engine, "rtf_ms", 0.0) or 0.0
            text = final.text if final is not None else ""
            if text:
                self.stats["finals"] += 1
            else:
                self.stats["empty_final"] += 1
            self._send(MsgType.ASR_FINAL_DOWN, env.ref,
                       {"engine": self.tier, "infer_ms": round(infer_ms, 3),
                        "rtf_ms": round(rtf_ms, 4)},
                       text.encode("utf-8"))
            self._current_ref = None
            self._sentence_engine = None
            self._last_text = ""

    # ------------------------------------------------------------------ 热切换

    def apply(self, assignment: Any) -> float:
        """换 recognizer 指针（句边界生效：在途句绑定旧引擎直到 EOS）。"""
        t0 = time.perf_counter()
        tier = assignment.tier
        if tier == self.tier:
            return (time.perf_counter() - t0) * 1000
        eng = self.pools.asr.get(tier)
        if eng is None:
            eng = self.pools._make_asr(tier)
            self.pools.asr[tier] = eng
        self._engine = eng
        self.tier = tier
        return (time.perf_counter() - t0) * 1000

    @property
    def assignment_key(self) -> tuple[str, str]:
        return ("server", self.tier)

    def stop(self) -> None:
        # 引擎由池共享，不在此销毁；丢当前流状态
        with self._lock:
            if self._sentence_engine is not None:
                try:
                    self._sentence_engine.reset()
                except Exception:  # noqa: BLE001
                    pass
                self._current_ref = None
                self._sentence_engine = None
