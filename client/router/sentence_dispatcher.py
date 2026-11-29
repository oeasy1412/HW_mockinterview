"""句边界评分调度：去重 / 空句跳过 / 本地直调 / 远端 in-flight + 超时兜底。
线程约束：on_sentence_close 与 poll 必须同一消费线程串行调用；remote_submit 的 Future 可能在网络线程 settle——poll 只读其 done()/result()。"""

from __future__ import annotations

import dataclasses
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable

from common.backends.base import ScoreBackend
from common.backends.types import ScoreResult
from common.engines.score_engine import RuleBackend

from client.monitor.profiler import prof

RemoteSubmit = Callable[[int, str, str], Future]
OnResult = Callable[[ScoreResult, float], None]


@dataclass(slots=True)
class _Pending:
    """一条远端在途评分：结果与兜底所需的全部上下文。"""

    future: Future
    ts_ms: float  # 句 close 时刻（on_result 第二参 / e2e 统计锚点）
    text: str
    rubric_id: str
    submitted_at: float  # perf_counter（超龄判定）
    close_seq: int  # 提交时的句边界序号（straggler 判定）
    settled_seq: int = 0  # settle 时刻的句边界序号（settle 线程写；> close_seq 即 straggler）


class _DoneRing(deque):
    """有界已收口 sid 环：保留 set 风格 add() 调用点，防无界增长。"""

    add = deque.append


class SentenceDispatcher:
    """句边界评分调度器（client 持有句提交权）：同 sid 去重、短句跳过、远端超龄 fallback 兜底；straggler=越过后续句边界的结果按 sid 归位照收。
    poll 单线程调用（与 on_sentence_close 同线程）；settled_seq 为 settle 线程单字段写、GIL 原子免锁。"""

    def __init__(
        self,
        local: ScoreBackend,
        fallback: ScoreBackend | None = None,
        remote_submit: RemoteSubmit | None = None,
        on_result: OnResult | None = None,
        min_chars: int = 2,
        remote_timeout_s: float = 3.0,
    ) -> None:
        self._local = local
        self._fallback = fallback if fallback is not None else RuleBackend()
        self._remote_submit = remote_submit
        self._on_result = on_result
        self._min_chars = min_chars
        self._remote_timeout_s = remote_timeout_s
        self._inflight: dict[int, _Pending] = {}
        # 有界防增长；in 判断 O(n) 但 n≤512，语义同 set（旧 sid 重复收口极罕见）
        self._done: _DoneRing = _DoneRing(maxlen=512)
        self._close_seq = 0
        self._stats = {
            "submitted": 0,
            "dedup": 0,
            "skipped": 0,
            "fallback": 0,
            "completed": 0,
            "straggler": 0,
        }

    def on_sentence_close(self, sid: int, text: str, rubric_id: str, ts_ms: float) -> None:
        """句收口：按 placement 提交评分（去重 → 跳过 → 本地直调/远端在途）。"""
        if sid in self._done:
            self._stats["dedup"] += 1
            return
        self._close_seq += 1  # 句边界事件（去重不计）
        if len(text.strip()) < self._min_chars:
            self._stats["skipped"] += 1
            return
        self._done.add(sid)
        self._stats["submitted"] += 1  # 接受评分的句（本地/远端同计）
        t_submit = time.perf_counter()  # 评分提交时刻（score_e2e 打点起点）
        if self._remote_submit is None:
            result = dataclasses.replace(self._local.score(text, rubric_id), sentence_id=sid,
                                         rubric_id=rubric_id)
            self._stats["completed"] += 1
            # fault.score_e2e_ms 口径：句提交评分→结果交付上屏回调（含本地推理）
            self._emit(result, ts_ms, (time.perf_counter() - t_submit) * 1000.0)
            return
        future = self._remote_submit(sid, text, rubric_id)
        pending = _Pending(
            future=future,
            ts_ms=ts_ms,
            text=text,
            rubric_id=rubric_id,
            submitted_at=time.perf_counter(),
            close_seq=self._close_seq,
        )
        future.add_done_callback(lambda _f, p=pending: self._mark_settled(p))
        self._inflight[sid] = pending

    def _mark_settled(self, p: _Pending) -> None:
        """记录 future settle 时刻的句边界序号（在 settle 线程执行）。"""
        p.settled_seq = self._close_seq

    def poll(self, timeout_s: float = 0.0) -> list[ScoreResult]:
        """drain in-flight：已完成盖章交付，超龄 fallback 兜底；timeout_s>0 时最多等其秒数，0=单次快照。"""
        deadline = time.perf_counter() + max(0.0, timeout_s)
        while True:
            results = self._drain_once()
            if not self._inflight or time.perf_counter() >= deadline:
                return results
            time.sleep(min(0.01, deadline - time.perf_counter()))

    def _drain_once(self) -> list[ScoreResult]:
        results: list[ScoreResult] = []
        for sid, p in list(self._inflight.items()):
            if p.future.done():
                del self._inflight[sid]
                if not p.future.cancelled() and p.future.exception() is None:
                    result = dataclasses.replace(p.future.result(), sentence_id=sid,
                                                 rubric_id=p.rubric_id)
                    self._stats["completed"] += 1
                    if p.settled_seq > p.close_seq:
                        self._stats["straggler"] += 1  # 完成时刻已越过后续句边界
                    # fault.score_e2e_ms 口径（远端路径）：提交→future 结算交付
                    self._emit(result, p.ts_ms,
                               (time.perf_counter() - p.submitted_at) * 1000.0)
                    results.append(result)
                    continue
                # 异常（远端桩超时抛 ScoreTimeout）或取消 → 规则兜底并计数
                results.append(self._rescue(sid, p))
            elif time.perf_counter() - p.submitted_at > self._remote_timeout_s:
                del self._inflight[sid]
                results.append(self._rescue(sid, p))
        return results

    def _rescue(self, sid: int, p: _Pending) -> ScoreResult:
        """超龄/异常/取消的句：就地 fallback 兜底，盖 sid 交付。"""
        self._inflight.pop(sid, None)
        result = dataclasses.replace(self._fallback.score(p.text, p.rubric_id), sentence_id=sid,
                                     rubric_id=p.rubric_id)
        self._stats["fallback"] += 1
        # 兜底路径同口径：提交→fallback 结果交付
        self._emit(result, p.ts_ms, (time.perf_counter() - p.submitted_at) * 1000.0)
        return result

    def _emit(self, result: ScoreResult, ts_ms: float,
              e2e_ms: float | None = None) -> None:
        # score_e2e 打点：e2e_ms 为空（理论不可达）时跳过，不打断上屏
        if e2e_ms is not None:
            prof.emit("fault.score_e2e_ms", e2e_ms)
        if self._on_result is not None:
            self._on_result(result, ts_ms)

    def switch_local(self, backend: ScoreBackend) -> None:
        """句边界生效的引擎切换：在途句继续用旧引擎（poll 时结算），新句用新引擎。"""
        self._local = backend

    def switch_remote(self, remote_submit: "RemoteSubmit | None") -> None:
        """切远端提交（None = 回本地直调）。在途句照常结算。"""
        self._remote_submit = remote_submit

    @property
    def stats(self) -> dict[str, int]:
        """计数快照（拷贝；调用方可自由比对）。"""
        return dict(self._stats)
