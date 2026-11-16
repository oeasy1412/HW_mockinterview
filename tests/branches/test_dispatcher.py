"""SentenceDispatcher 全语义合成桩测试（无真实模型）。
覆盖 sid 去重、短句跳过、本地直调盖章、remote future 完成与超时兜底、straggler 跨边界计数。"""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any

from client.router.sentence_dispatcher import SentenceDispatcher
from common.backends.types import ScoreResult
from common.engines.score_engine import RuleBackend


class Sink:
    """on_result 收集器。"""

    def __init__(self) -> None:
        self.items: list[tuple[ScoreResult, float]] = []

    def __call__(self, result: ScoreResult, ts_ms: float) -> None:
        self.items.append((result, ts_ms))


class FakeRemote:
    """远端提交桩：每句一个手动 Future（测试里手动 settle）。"""

    def __init__(self) -> None:
        self.futures: dict[int, Future] = {}
        self.calls: list[tuple[int, str, str]] = []

    def __call__(self, sid: int, text: str, rubric_id: str) -> Future:
        self.calls.append((sid, text, rubric_id))
        f: Future = Future()
        self.futures[sid] = f
        return f


class SpyFallback:
    """兜底桩：记录 (text, rubric_id)，返回可识别结果。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def score(self, answer: str, rubric_id: str) -> ScoreResult:
        self.calls.append((answer, rubric_id))
        return ScoreResult(
            sentence_id=0,
            choice=[],
            score={"对策质量": 1.0},
            off_topic=True,
            confidence=0.0,
            engine="rubric",
        )


def remote_result() -> ScoreResult:
    return ScoreResult(
        sentence_id=0,  # 未盖章原貌：dispatcher 必须覆盖为 sid
        choice=["党建引领"],
        score={"对策质量": 4.0},
        off_topic=False,
        confidence=0.9,
        engine="laya-322M",
    )


class TestAsyncLocalSubmit:
    """本机 laya 异步提交缝：句收口不被推理阻塞（三支路并行的关键保证）。"""

    def test_on_sentence_close_returns_before_inference_completes(self) -> None:
        import threading
        import time as time_mod

        from common.backends.types import ScoreResult as SR

        slow = SR(sentence_id=0, choice=["优点"], score={"对策质量": 4.0},
                  off_topic=False, confidence=0.8, engine="laya-322M")
        release = threading.Event()
        calls: list[str] = []

        def slow_submit(sid: int, text: str, rubric_id: str) -> Future:
            calls.append(rubric_id)

            def run() -> SR:
                release.wait(2.0)  # 模拟 laya 385ms 推理未完成
                return SR(sentence_id=0, choice=["优点"], score={"对策质量": 4.0},
                          off_topic=False, confidence=0.9, engine="laya-322M")

            f: Future = Future()
            threading.Thread(target=lambda: f.set_result(run()), daemon=True).start()
            return f

        sink = Sink()
        d = SentenceDispatcher(local=RuleBackend(), remote_submit=slow_submit, on_result=sink)
        t0 = time_mod.perf_counter()
        d.on_sentence_close(1, "我的优点是擅长数据分析。", "interview-v1-strengths-weaknesses", 100.0)
        elapsed = time_mod.perf_counter() - t0
        assert elapsed < 0.1  # 句收口立即返回（评分在别的线程跑）——三支路并行
        release.set()
        out = d.poll(2.0)
        assert len(out) == 1 and out[0].rubric_id == "interview-v1-strengths-weaknesses"
        assert out[0].sentence_id == 1 and calls == ["interview-v1-strengths-weaknesses"]


class TestLocalDirect:
    def test_stamps_sentence_id_and_emits(self) -> None:
        sink = Sink()
        d = SentenceDispatcher(local=RuleBackend(), on_result=sink)
        d.on_sentence_close(7, "我的优点是擅长数据分析。", "interview-v1-strengths-weaknesses", ts_ms=1234.5)
        assert len(sink.items) == 1
        r, ts = sink.items[0]
        assert r.sentence_id == 7  # 本地结果盖章
        assert r.choice  # 规则层命中
        assert ts == 1234.5  # 透传句 close 时刻
        s = d.stats
        assert s["submitted"] == 1 and s["completed"] == 1
        assert s["dedup"] == 0 and s["skipped"] == 0 and s["fallback"] == 0

    def test_dedup_duplicate_close(self) -> None:
        sink = Sink()
        d = SentenceDispatcher(local=RuleBackend(), on_result=sink)
        d.on_sentence_close(1, "自我介绍与项目", "q-self-intro", 10.0)
        d.on_sentence_close(1, "自我介绍与项目", "q-self-intro", 11.0)  # ASR 重冲刷
        assert len(sink.items) == 1  # 第二份丢
        assert d.stats["dedup"] == 1
        assert d.stats["completed"] == 1

    def test_skip_short_text(self) -> None:
        sink = Sink()
        d = SentenceDispatcher(local=RuleBackend(), on_result=sink)
        d.on_sentence_close(1, "好", "q-self-intro", 1.0)  # 1 字 < 2
        d.on_sentence_close(2, "   ", "q-self-intro", 2.0)  # 去空格后为空
        d.on_sentence_close(3, " 嗯。 ", "q-self-intro", 3.0)  # 去空格后 2 字 → 不跳过
        assert [r.sentence_id for r, _ in sink.items] == [3]
        assert d.stats["skipped"] == 2
        assert d.stats["submitted"] == 1  # sid=3 正常提交
        assert d.poll() == []

class TestRemote:
    def test_future_done_path(self) -> None:
        sink = Sink()
        remote = FakeRemote()
        d = SentenceDispatcher(local=RuleBackend(), remote_submit=remote, on_result=sink)
        d.on_sentence_close(5, "应坚持党建引领。", "interview-v1-strengths-weaknesses", 100.0)
        assert remote.calls == [(5, "应坚持党建引领。", "interview-v1-strengths-weaknesses")]
        assert d.poll() == []  # 未 settle → 无产出
        remote.futures[5].set_result(remote_result())
        out = d.poll()
        assert len(out) == 1
        assert out[0].sentence_id == 5  # 远端结果盖章
        assert out[0].engine == "laya-322M"
        assert sink.items[0][1] == 100.0  # on_result 带原句 close 时刻
        s = d.stats
        assert s["submitted"] == 1 and s["completed"] == 1 and s["straggler"] == 0

    def test_poll_waits_then_drains(self) -> None:
        """timeout_s>0：settle 发生在等待窗口内也能 drain（10ms 步进忙等）。"""
        import threading

        remote = FakeRemote()
        d = SentenceDispatcher(local=RuleBackend(), remote_submit=remote)
        d.on_sentence_close(9, "应坚持党建引领。", "interview-v1-strengths-weaknesses", 0.0)

        def settle_later() -> None:
            remote.futures[9].set_result(remote_result())

        threading.Thread(target=settle_later, daemon=True).start()
        out = d.poll(timeout_s=1.0)
        assert [r.sentence_id for r in out] == [9]

    def test_timeout_fallback_internal_rule(self) -> None:
        """超龄（remote_timeout_s=0 即超龄）未完成 → 就地 RuleBackend 兜底 + fallback 计数。"""
        remote = FakeRemote()
        d = SentenceDispatcher(
            local=RuleBackend(), remote_submit=remote, remote_timeout_s=0.0
        )
        d.on_sentence_close(3, "今天天气真不错", "interview-v1-strengths-weaknesses", 50.0)
        out = d.poll()
        assert len(out) == 1
        assert out[0].sentence_id == 3
        assert out[0].engine == "rubric"
        assert out[0].off_topic is True  # 规则层零命中 → 偏题（确定性兜底）
        s = d.stats
        assert s["fallback"] == 1 and s["completed"] == 0 and s["submitted"] == 1
        assert d.poll() == []  # inflight 已清

    def test_timeout_fallback_injected_backend(self) -> None:
        """构造传入的 fallback 优先于内部 RuleBackend，且收到原始 text/rubric。"""
        remote = FakeRemote()
        spy = SpyFallback()
        d = SentenceDispatcher(
            local=RuleBackend(), fallback=spy, remote_submit=remote, remote_timeout_s=0.0
        )
        d.on_sentence_close(4, "谈谈你的治理思路", "interview-v1-strengths-weaknesses", 7.0)
        out = d.poll()
        assert spy.calls == [("谈谈你的治理思路", "interview-v1-strengths-weaknesses")]
        assert out[0].sentence_id == 4
        assert out[0].confidence == 0.0  # SpyFallback 的可识别结果
        assert d.stats["fallback"] == 1

    def test_straggler_crosses_close_boundary(self) -> None:
        """结果在后续句 close 之后才完成 → straggler 计数，按 sid 照收。"""
        remote = FakeRemote()
        d = SentenceDispatcher(local=RuleBackend(), remote_submit=remote)
        d.on_sentence_close(1, "第一句自我介绍", "q-self-intro", 1.0)
        d.on_sentence_close(2, "第二句讲难点", "q-hard-problem", 2.0)  # 边界推进
        remote.futures[1].set_result(remote_result())
        out = d.poll()
        assert [r.sentence_id for r in out] == [1]  # 跨边界迟到照收
        assert d.stats["straggler"] == 1

    def test_no_straggler_same_boundary(self) -> None:
        """settle 发生在下一个 close 之前 → 正常完成，不计 straggler。"""
        remote = FakeRemote()
        d = SentenceDispatcher(local=RuleBackend(), remote_submit=remote)
        d.on_sentence_close(1, "第一句自我介绍", "q-self-intro", 1.0)
        remote.futures[1].set_result(remote_result())
        d.on_sentence_close(2, "第二句讲难点", "q-hard-problem", 2.0)
        out = d.poll()
        assert {r.sentence_id for r in out} == {1}
        assert d.stats["straggler"] == 0
        assert d.stats["completed"] == 1

    def test_mixed_done_and_pending(self) -> None:
        remote = FakeRemote()
        d = SentenceDispatcher(local=RuleBackend(), remote_submit=remote)
        d.on_sentence_close(1, "甲句", "q-self-intro", 1.0)
        d.on_sentence_close(2, "乙句", "q-self-intro", 2.0)
        remote.futures[2].set_result(remote_result())
        out = d.poll()
        assert [r.sentence_id for r in out] == [2]  # 只 drain 已完成者
        assert d.stats["completed"] == 1


class TestBookkeeping:
    def test_poll_empty(self) -> None:
        d = SentenceDispatcher(local=RuleBackend())
        assert d.poll() == []
        assert d.poll(timeout_s=0.02) == []  # 无在途者不等待

    def test_exception_future_falls_back(self) -> None:
        """远端 future 带异常（桩超时抛 ScoreTimeout）→ rule 兜底 + fallback 计数，不冒泡。"""
        remote = FakeRemote()
        sink = Sink()
        d = SentenceDispatcher(local=RuleBackend(), remote_submit=remote, on_result=sink)
        d.on_sentence_close(6, "应坚持党建引领。", "interview-v1-strengths-weaknesses", 60.0)
        remote.futures[6].set_exception(RuntimeError("ScoreTimeout"))
        out = d.poll()
        assert len(out) == 1
        assert out[0].sentence_id == 6
        assert out[0].engine == "rubric"  # 就地规则兜底
        assert d.stats["fallback"] == 1 and d.stats["completed"] == 0
        assert len(sink.items) == 1

    def test_stats_snapshot_is_copy(self) -> None:
        d = SentenceDispatcher(local=RuleBackend())
        snap: dict[str, int] = d.stats
        snap["completed"] = 999
        assert d.stats["completed"] == 0

    def test_result_total_invariant(self) -> None:
        """completed + fallback == 已交付结果数（Sink 收到的条数）。"""
        sink = Sink()
        remote = FakeRemote()
        d = SentenceDispatcher(
            local=RuleBackend(), remote_submit=remote, on_result=sink, remote_timeout_s=0.0
        )
        d.on_sentence_close(1, "甲", "q-self-intro", 1.0)  # 跳过
        d.on_sentence_close(2, "完整句子够长", "q-self-intro", 2.0)  # 超时兜底
        d.on_sentence_close(2, "完整句子够长", "q-self-intro", 3.0)  # 去重
        d.on_sentence_close(3, "另一句完整答案", "q-self-intro", 4.0)  # 在途
        remote.futures[3].set_result(remote_result())
        d.poll()
        s: dict[str, Any] = d.stats
        assert s["skipped"] == 1 and s["dedup"] == 1
        assert s["fallback"] == 1 and s["completed"] == 1 and s["straggler"] == 0
        assert len(sink.items) == s["completed"] + s["fallback"]
