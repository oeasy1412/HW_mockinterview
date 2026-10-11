"""句边界评分调度（02 计划 §6.4）：去重 / 空句跳过 / 本地直调 / 远端 in-flight + 超时兜底。

线程模型（最低要求）：``on_sentence_close`` 与 :meth:`poll` 由同一消费线程串行调用
（client 单点提交，提交顺序天然单调）；``remote_submit`` 返回的 Future 可能在网络线程
settle——poll 只读其 done()/result()，不做写竞争。
"""

from __future__ import annotations

import dataclasses
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable

from common.backends.base import ScoreBackend
from common.backends.types import ScoreResult
from common.engines.score_engine import RuleBackend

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


class SentenceDispatcher:
    """句边界评分调度器（client 持有句提交权）。

    - 同 sid 二次 close（ASR 重冲刷）→ 去重丢弃，计 dedup。
    - 去空格后长度 < min_chars → 不评分不出结果，计 skipped。
    - remote_submit 为 None → local.score 直调，dataclasses.replace 盖 sentence_id。
    - 否则 future 入 inflight；poll() drain 已完成者（盖章 + on_result），
      超龄（> remote_timeout_s）未完成 → fallback 就地兜底（缺省内部 RuleBackend），计 fallback。
    - 完成时刻已越过后续 on_sentence_close 边界的结果计 straggler（在途句跨切换照收、按 sid 归位）。

    poll 约束：单线程调用（与 on_sentence_close 同线程，见模块 docstring）。
    stats 键：submitted / dedup / skipped / fallback / completed / straggler；
    completed+fallback == 已交付结果总数。线程备注（最低要求）：settled_seq 由 settle 线程经
    add_done_callback 单字段写入、poll 线程读取——GIL 下 int 赋值原子，无复合不变量，免锁。
    """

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
        self._done: set[int] = set()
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
        if self._remote_submit is None:
            result = dataclasses.replace(self._local.score(text, rubric_id), sentence_id=sid)
            self._stats["completed"] += 1
            self._emit(result, ts_ms)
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
        """drain in-flight：已完成 → 盖章交付；超龄未完成 → fallback 兜底。

        timeout_s>0 时在仍有在途者时最多等待其秒数（10ms 步进）；0 = 单次快照。
        返回本次交付的 ScoreResult（sentence_id 已盖章）。
        """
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
                    result = dataclasses.replace(p.future.result(), sentence_id=sid)
                    self._stats["completed"] += 1
                    if p.settled_seq > p.close_seq:
                        self._stats["straggler"] += 1  # 完成时刻已越过后续句边界
                    self._emit(result, p.ts_ms)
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
        result = dataclasses.replace(self._fallback.score(p.text, p.rubric_id), sentence_id=sid)
        self._stats["fallback"] += 1
        self._emit(result, p.ts_ms)
        return result

    def _emit(self, result: ScoreResult, ts_ms: float) -> None:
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
