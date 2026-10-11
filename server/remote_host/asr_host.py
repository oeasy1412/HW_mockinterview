"""AsrHost —— server 语音支路：每句一流 + 0x22/0x23/0x24 回流 + 双模型常驻指针切换。

句生命周期：首个 AUDIO_UP 建 0x22/流；AUDIO_EOS 冲刷 0x24。ref 小于当前句 → 丢弃+计数。
模型切换：apply 换指针；当前句继续用旧引擎（句首绑定），新句自然用新模型（句边界生效）。
Opus：不做 host 级解码——AudioChunk(codec="opus", payload=0x20 原始组包) 直送引擎
（common/codec OpusDecoder 单发限制 + 预置延迟见 common/engines/asr_engine._payload_f32）。

推理线程（B2-09）：transcribe/close_sentence 全在 daemon worker 出队执行（照 ScoreHost
模式）；handle_audio/handle_eos 只入队立即返回——ASR 解码不再阻塞事件循环（探测
burst/心跳/快照与解码解耦）。队列无界（D10：音频丢 chunk=缺字，不设深度上限；
句内保序由 FIFO 天然成立，stale-ref 守卫在消费端按入队序求值，语义与内联版一致）。
"""

import queue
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
        self._lock = threading.Lock()  # 保护句状态（生产者在 gateway 循环线程，消费者在 worker）
        self._current_ref: int | None = None
        self._sentence_engine: Any = None
        self._last_text = ""
        # 无界无损队列（D10）：入队项 ("audio"|"eos", env, rx_mono_ms)；None = stop 哨兵
        self._q: "queue.Queue[tuple[str, Envelope, float] | None]" = queue.Queue()
        self._stop_ev = threading.Event()
        self._thread = threading.Thread(target=self._run, name="asr-host", daemon=True)
        self._thread.start()
        self.stats = {"sentences": 0, "partials": 0, "finals": 0, "stale": 0, "empty_final": 0}

    # ------------------------------------------------------------------ 上行入口

    def handle_audio(self, env: Envelope, rx_mono_ms: float) -> None:
        """只入队立即返回（B2-09）：解码在 worker，事件循环零阻塞。"""
        self._q.put_nowait(("audio", env, rx_mono_ms))

    def handle_eos(self, env: Envelope, rx_mono_ms: float) -> None:
        self._q.put_nowait(("eos", env, rx_mono_ms))

    # ------------------------------------------------------------------ 推理线程

    def _run(self) -> None:
        while True:
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                if self._stop_ev.is_set():
                    break
                continue
            if self._stop_ev.is_set() or item is None:
                self._q.task_done()
                self._drop_stream()
                break
            kind, env, rx_mono_ms = item
            try:
                if kind == "audio":
                    self._consume_audio(env)
                else:
                    self._consume_eos(env)
            except Exception:  # noqa: BLE001 - 单块失败不杀 worker
                log.exception("asr worker failed (%s ref=%s)", kind, env.ref)
            finally:
                self._q.task_done()  # 配合 q.join/unfinished_tasks 的排空观测

    def _consume_audio(self, env: Envelope) -> None:
        ref = env.ref
        send_ready = False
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
                send_ready = True
            codec = str(env.meta.get("codec", "opus-24k"))
            chunk = AudioChunk(ts_ms=env.ts_ms, seq=0, payload=env.payload,
                               codec="opus" if codec.startswith("opus") else "pcm",
                               pcm_ms=float(env.meta.get("pcm_ms", 100)), sample_rate=16000)
            eng = self._sentence_engine
        if send_ready:
            # session.send 经下行门控线程安全（与 pose/score worker 同路径）
            self._send(MsgType.ASR_READY_DOWN, ref,
                       {"engine": self.tier, "warmup_ms": warmup_ms})
        # transcribe 在锁外：生产者的 stale 守卫不被解码耗时串行化
        t0 = time.perf_counter()
        outs = eng.transcribe(chunk)
        infer_ms = (time.perf_counter() - t0) * 1000
        with self._lock:
            fresh = [t for t in outs if t.text != self._last_text]
            if fresh:
                self._last_text = fresh[-1].text
                self.stats["partials"] += len(fresh)
        for t in fresh:
            self._send(MsgType.ASR_PARTIAL_DOWN, ref,
                       {"engine": self.tier, "infer_ms": round(infer_ms, 3)},
                       t.text.encode("utf-8"))

    def _consume_eos(self, env: Envelope) -> None:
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

    def _drop_stream(self) -> None:
        """弃当前流状态（stop/哨兵路径；引擎调用只在 worker 线程——单线程约束）。"""
        with self._lock:
            eng = self._sentence_engine
            self._current_ref = None
            self._sentence_engine = None
            self._last_text = ""
        if eng is not None:
            try:
                eng.reset()
            except Exception:  # noqa: BLE001
                log.exception("asr engine reset failed on stop")

    # ------------------------------------------------------------------ 热切换

    def apply(self, assignment: Any) -> float:
        """换 recognizer 指针（句边界生效：在途句绑定旧引擎直到 EOS）。"""
        t0 = time.perf_counter()
        tier = assignment.tier
        if tier == self.tier:
            return (time.perf_counter() - t0) * 1000
        eng = self.pools.asr.get(tier)
        if eng is None:
            # 未预热档冷建走 ensure_asr（拿 pools 锁；B2-12——原裸调私有 _make_asr
            # 并无锁写 pools.asr，与 ensure_* 语义分裂）
            eng = self.pools.ensure_asr(tier)
        self._engine = eng
        self.tier = tier
        return (time.perf_counter() - t0) * 1000

    @property
    def assignment_key(self) -> tuple[str, str]:
        return ("server", self.tier)

    def stop(self) -> None:
        """停 worker：事件+哨兵双保险唤醒，弃当前流状态后退出（引擎由池共享，不销毁）。"""
        self._stop_ev.set()
        self._q.put_nowait(None)  # 唤醒 get 等待 → _drop_stream → break
        self._thread.join(timeout=1.0)
