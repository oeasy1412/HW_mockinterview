"""同签名契约测试基类：本地/远程桩互换的保证机制。

混入类；self.make_backend() 由具体测试子类实现，返回被测后端。
远程桩（02 计划）只需同样混入即可跑同一组用例。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .types import AudioChunk, Frame, Keypoints, ScoreResult, Transcription, validate_keypoints


def _frame(ts_ms: float, seq: int, width: int = 64, height: int = 64) -> Frame:
    return Frame(ts_ms=ts_ms, frame_seq=seq, jpeg=b"", width=width, height=height)


class PoseBackendContract:
    """姿态后端契约。用法：class TestX(PoseBackendContract): make_backend = lambda self: X()"""

    def make_backend(self) -> Any:
        raise NotImplementedError

    def test_estimate_shape(self) -> None:
        be = self.make_backend()
        kp = be.estimate(_frame(0.0, 0))
        assert kp is None or isinstance(kp, Keypoints)
        if kp is not None:
            validate_keypoints(kp.pts)  # shape/dtype/range 全查

    def test_ts_seq_monotonic(self) -> None:
        be = self.make_backend()
        prev_ts = -1.0
        for i in range(10):
            kp = be.estimate(_frame(float(i * 33), i))
            assert kp is not None
            assert kp.ts_ms >= prev_ts  # ts_ms 非降
            prev_ts = kp.ts_ms
            assert kp.frame_seq == i  # frame_seq 透传

    def test_deterministic_still(self) -> None:
        be = self.make_backend()
        frame = _frame(100.0, 7)
        a = be.estimate(frame)
        b = be.estimate(frame)
        c = be.estimate(frame)
        assert a is not None and b is not None and c is not None
        assert np.allclose(a.pts, b.pts)
        assert np.allclose(b.pts, c.pts)  # 跟踪态确定性

    def test_warmup_no_throw(self) -> None:
        be = self.make_backend()
        be.warmup(3)
        kp = be.estimate(_frame(0.0, 0))
        assert kp is None or isinstance(kp, Keypoints)

    def test_reset_clears_state(self) -> None:
        be = self.make_backend()
        frame = _frame(0.0, 3)
        be.estimate(_frame(0.0, 0))
        be.estimate(_frame(33.0, 1))
        be.estimate(_frame(66.0, 2))
        be.reset()
        after = be.estimate(frame)
        fresh = self.make_backend().estimate(frame)
        assert after is not None and fresh is not None
        assert np.allclose(after.pts, fresh.pts)  # 伪 EMA 状态回初值


class ASRBackendContract:
    """ASR 后端契约（D6：transcribe → list[Transcription]，显式句生命周期）。"""

    def make_backend(self) -> Any:
        raise NotImplementedError

    def _chunk(self, ts_ms: float, seq: int, pcm_ms: float = 100.0) -> AudioChunk:
        return AudioChunk(ts_ms=ts_ms, seq=seq, payload=b"\x00" * 320, codec="pcm", pcm_ms=pcm_ms)

    def test_partial_then_final(self) -> None:
        be = self.make_backend()
        outs: list[Transcription] = []
        seq = 0
        # 小块喂入 → partial 增量
        for i in range(4):
            outs.extend(be.transcribe(self._chunk(float(i * 100), seq)))
            seq += 1
        partials = [t for t in outs if not t.final]
        assert partials, "expected at least one partial before sentence end"
        final = be.close_sentence()
        assert final.final is True
        assert final.text  # 句内已有累积文本
        assert final.sentence_id == partials[0].sentence_id  # 同句

    def test_sentence_id_monotonic_across_reset(self) -> None:
        be = self.make_backend()
        r1 = be.transcribe(self._chunk(0.0, 0))
        assert r1, "stub must emit at least one Transcription per non-empty chunk"
        sid1 = r1[0].sentence_id
        be.reset()
        r2 = be.transcribe(self._chunk(100.0, 1))
        assert r2, "stub must emit after reset"
        sid2 = r2[0].sentence_id
        assert sid2 > sid1  # 关键不变量：ID 零重置，严格递增

    def test_empty_chunk_no_throw(self) -> None:
        be = self.make_backend()
        out = be.transcribe(self._chunk(0.0, 0, pcm_ms=0.0))
        assert isinstance(out, list)

    def test_flush_twice_safe(self) -> None:
        be = self.make_backend()
        first = be.close_sentence()
        second = be.close_sentence()
        assert first.final and second.final
        assert second.sentence_id == first.sentence_id  # 幂等空 final 不推进计数


class ScoreBackendContract:
    """评分后端契约。

    P2-14：累积语义不在契约内——stub 句缓冲跨 score() 累积、真实引擎单句独立；
    单句恰一次 score() 调用由 SentenceDispatcher 保证，路由器不得依赖累积行为。
    """

    def make_backend(self) -> Any:
        raise NotImplementedError

    def test_hit_choice(self) -> None:
        be = self.make_backend()
        r = be.score("我先做一个自我介绍，然后讲项目。", "q-self-intro")
        assert any(k in r.choice for k in ("自我介绍", "项目"))
        assert r.sentence_id == 0  # 恒 0，dispatcher 盖章（D6）

    def test_off_topic_flag(self) -> None:
        be = self.make_backend()
        r = be.score("今天天气真不错。", "q-self-intro")
        assert r.off_topic is True

    def test_confidence_in_unit(self) -> None:
        be = self.make_backend()
        for ans in ("自我介绍与项目", "无关内容"):
            r = be.score(ans, "q-self-intro")
            assert 0.0 <= r.confidence <= 1.0

    def test_reset_between_sentences(self) -> None:
        be = self.make_backend()
        be.score("自我介绍项目团队", "q-self-intro")
        be.reset()  # 句边界切换清空句缓冲
        r = be.score("今天天气真不错。", "q-self-intro")
        assert r.off_topic is True  # 上一句内容不得泄漏进本句判定

    def test_engine_label_valid(self) -> None:
        be = self.make_backend()
        r = be.score("自我介绍", "q-self-intro")
        assert r.engine in ("laya-322M", "rubric")
