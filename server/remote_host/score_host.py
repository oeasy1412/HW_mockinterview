"""ScoreHost —— server 评分支路：句队列（深度 4 丢最旧并发 0x40 DROP_NOTICE）+ 单线程推理 + 0x31 回流。
引擎在出队时绑定（句边界生效）。
"""

from __future__ import annotations

import dataclasses
import queue
import threading
import time
from typing import Any

from common.schema.messages import MsgType, Envelope
from common.util.clock import MonoClock
from common.util.logging import get_logger

log = get_logger("dataplane.score_host")

_QUEUE_DEPTH = 4


class ScoreHost:
    def __init__(self, pools: Any, send: Any, clock: MonoClock | None = None,
                 depth: int = _QUEUE_DEPTH) -> None:
        self.pools = pools
        self._send = send
        self.clock = clock or MonoClock()
        self.tier = "laya-322M"
        self._q: "queue.Queue[tuple[Envelope, float]]" = queue.Queue(maxsize=depth)
        self._stop_ev = threading.Event()
        self._thread = threading.Thread(target=self._run, name="score-host", daemon=True)
        self._thread.start()
        self.stats = {"scored": 0, "dropped_backlog": 0, "errors": 0}

    # ------------------------------------------------------------------ 上行入口

    def handle_submit(self, env: Envelope, rx_mono_ms: float) -> None:
        item = (env, rx_mono_ms)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                dropped, _ = self._q.get_nowait()
                self.stats["dropped_backlog"] += 1
                self._send_drop_notice(dropped.ref, env.ref)
            except queue.Empty:  # pragma: no cover
                pass
            try:
                self._q.put_nowait(item)
            except queue.Full:  # pragma: no cover
                pass

    def _send_drop_notice(self, from_ref: int, to_ref: int) -> None:
        self._send(MsgType.DROP_NOTICE_DOWN, from_ref & 0xFFFFFFFF,
                   {"of_type": int(MsgType.SCORE_SUBMIT_UP), "from_seq": int(from_ref),
                    "to_seq": int(to_ref), "reason": "backlog"})

    # ------------------------------------------------------------------ 推理线程

    def _run(self) -> None:
        while not self._stop_ev.is_set():
            try:
                env, rx_ms = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                text = env.payload.decode("utf-8")
            except UnicodeDecodeError:
                self.stats["errors"] += 1
                continue
            engine = self._engine_for(str(env.meta.get("rubric_id", "")))
            t0 = time.perf_counter()
            try:
                result = engine.score(text, str(env.meta.get("rubric_id", "default")))
            except KeyError:
                # rubric 缺失且无 default → 本地 rule 语义兜底由引擎层处理；此处防御
                log.warning("score rubric missing for sid=%s", env.ref)
                self.stats["errors"] += 1
                continue
            except Exception:  # noqa: BLE001 - 引擎层兜底只覆盖构造期；推理期异常若不在此捕获会终止 worker 线程
                log.exception("score inference failed")
                self.stats["errors"] += 1  # 丢当前句保存活，后续语句继续处理
                continue
            infer_ms = (time.perf_counter() - t0) * 1000
            result = dataclasses.replace(result, sentence_id=env.ref)
            self.stats["scored"] += 1
            self._send(MsgType.SCORE_RESULT_DOWN, env.ref,
                       {"engine": result.engine, "choice": list(result.choice),
                        "score": dict(result.score), "off_topic": bool(result.off_topic),
                        "confidence": float(result.confidence), "infer_ms": round(infer_ms, 3)})

    def _engine_for(self, rubric_id: str) -> Any:
        return self.pools.ensure_score(self.tier)

    # ------------------------------------------------------------------ 热切换

    def apply(self, assignment: Any) -> float:
        """指针换档（出队时绑定 → 在途句用旧引擎完成，句边界生效）。"""
        t0 = time.perf_counter()
        tier = assignment.tier
        if tier == self.tier:
            return (time.perf_counter() - t0) * 1000
        if tier not in self.pools.score:
            self.pools.ensure_score(tier)
        self.tier = tier
        return (time.perf_counter() - t0) * 1000

    @property
    def assignment_key(self) -> tuple[str, str]:
        return ("server", self.tier)

    def stop(self) -> None:
        self._stop_ev.set()
        self._thread.join(timeout=1.0)
