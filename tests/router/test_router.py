"""BranchRouter 全语义单测（MockBackend，不加载真模型）。
覆盖：epoch 不增被拒、pose 同端换档/跨端迁移 crossfaded 与 800ms 回滚、asr resubscribe/model-swap、score 句边界、fail_l3 命名空间、feed_audio 端到端字幕锚定、sid 零重置。"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from client.router.branch_router import (
    DETAIL_CROSSFADED,
    DETAIL_MODEL_SWAPPED,
    DETAIL_RETIRED,
    DETAIL_RESUBSCRIBED,
    DETAIL_ROLLED_BACK,
    DETAIL_SENTENCE_BOUNDARY,
    DETAIL_SKIPPED,
    BranchRouter,
    PlacementAck,
)
from client.router.subtitle_anchor import SubtitleAnchor
from common.backends.stub import SyntheticASRBackend, SyntheticScoreBackend
from common.backends.types import AudioChunk, Frame, Keypoints
from common.schema.placement import Assignment, PlacementConfig, Reason
from common.util.clock import MonoClock


# --------------------------------------------------------------------------- mocks


@dataclass
class MockKp:
    tier: str = "mock"
    reset_count: int = 0


class MockPoseBackend:
    """同签名姿态 mock：estimate 返回确定性正弦关键点。"""

    def __init__(self, tier: str = "c1", det: bool = True, delay_ms: float = 0.0) -> None:
        self.tier = tier
        self.det = det
        self.delay_ms = delay_ms
        self.reset_count = 0
        self.estimate_calls = 0

    def estimate(self, frame: Frame) -> Keypoints | None:
        self.estimate_calls += 1
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000)
        if not self.det:
            return None
        pts = np.zeros((33, 4), dtype=np.float32)
        pts[:, 0] = 0.5 + 0.1 * (frame.frame_seq % 7) / 7
        pts[:, 1] = 0.5
        pts[:, 3] = 1.0
        return Keypoints(ts_ms=frame.ts_ms, frame_seq=frame.frame_seq, pts=pts)

    def warmup(self, frames: int = 3) -> None:
        return None

    def reset(self) -> None:
        self.reset_count += 1


class MockASRBackend:
    """同签名 ASR mock：脚本喂字，显式句生命周期。"""

    def __init__(self, tier: str = "mock-asr", text_per_chunk: str = "字") -> None:
        self.tier = tier
        self.text_per_chunk = text_per_chunk
        self.sid = 0
        self.open_count = 0
        self.close_count = 0
        self._open = False
        self._text = ""

    def open_sentence(self) -> int:
        self.open_count += 1
        if not self._open:
            self._open = True
            self._text = ""
        return self.sid

    def transcribe(self, chunk: AudioChunk) -> list:
        if not self._open:
            self.open_sentence()
        self._text += self.text_per_chunk
        from common.backends.types import Transcription
        return [Transcription(text=self._text, final=False, sentence_id=self.sid,
                              ts_ms=chunk.ts_ms)]

    def close_sentence(self):
        self.close_count += 1
        from common.backends.types import Transcription
        out = Transcription(text=self._text, final=True, sentence_id=self.sid,
                            ts_ms=self.sid * 100.0)
        if self._open:
            self._open = False
            self._text = ""
            self.sid += 1
        return out

    def reset(self) -> None:
        self._open = False
        self._text = ""
        self.sid += 1


class MockScoreBackend:
    def __init__(self, engine: str = "rubric") -> None:
        self.engine = engine
        self.calls: list[tuple[str, str]] = []

    def score(self, answer: str, rubric_id: str):
        from common.backends.types import ScoreResult
        self.calls.append((answer, rubric_id))
        return ScoreResult(sentence_id=0, choice=["命中"], score={"d": 3.0},
                           off_topic=False, confidence=0.8, engine=self.engine)

    def reset(self) -> None:
        return None

class FakeSyncSender:
    """0x13 记录器。"""

    def __init__(self) -> None:
        self.sent: list[tuple[str, int, float]] = []

    def __call__(self, to: str, epoch: int, alpha: float) -> bool:
        self.sent.append((to, epoch, alpha))
        return True


# --------------------------------------------------------------------------- helpers

def make_cfg(epoch: int, *, pose=("server", "c1"), asr=("server", "paraformer-large-int8"),
             score=("server", "laya-322M"), reason=Reason.EV_MANUAL) -> PlacementConfig:
    return PlacementConfig(
        epoch=epoch, tier=None, reason=reason, origin_ts_ms=0.0,
        assignments={
            "pose": Assignment(side=pose[0], tier=pose[1], params={"fps": 15, "preset": "320x240"}),
            "asr": Assignment(side=asr[0], tier=asr[1]),
            "score": Assignment(side=score[0], tier=score[1]),
        },
    )


def make_router(cfg: PlacementConfig, **kw) -> tuple[BranchRouter, dict]:
    mocks = {
        "pose_c1": MockPoseBackend("c1"),
        "pose_c0": MockPoseBackend("c0"),
        "asr": MockASRBackend("paraformer"),
        "asr_14m": MockASRBackend("zipformer-14m"),
        "score_laya": MockScoreBackend("laya-322M"),
        "score_rule": MockScoreBackend("rubric"),
        "sync": FakeSyncSender(),
        "subtitles": [],
        "scores": [],
    }
    def on_subtitle(sid, text, final, ts):
        mocks["subtitles"].append((sid, text, final, ts))
    def on_score(r):
        mocks["scores"].append(r)
    from client.router.pose_smoothing import CrossfadeBuffer, EmaSmoother
    from client.router.sentence_dispatcher import SentenceDispatcher
    dispatcher = SentenceDispatcher(
        local=mocks["score_laya"], fallback=mocks["score_rule"],
        on_result=lambda r, ts: mocks["scores"].append(r))
    router = BranchRouter(
        cfg, clock=MonoClock(),
        pose_local={"c1": mocks["pose_c1"], "c0": mocks["pose_c0"]},
        asr_local={"paraformer-large-int8": mocks["asr"],
                   "zipformer-zh-14M-int8": mocks["asr_14m"]},
        score_local={"laya-322M": mocks["score_laya"], "rubric": mocks["score_rule"]},
        smoother=EmaSmoother(alpha=0.35),
        crossfade=CrossfadeBuffer(),
        anchor=SubtitleAnchor(),
        dispatcher=dispatcher,
        sync_sender=mocks["sync"],
        on_subtitle=on_subtitle,
        on_score=on_score,
        **kw)
    return router, mocks


def chunk(seq: int, ts_ms: float = 0.0, pcm_ms: float = 100.0) -> AudioChunk:
    return AudioChunk(ts_ms=ts_ms, seq=seq, payload=b"\x00" * 3200, codec="pcm",
                      pcm_ms=pcm_ms)


# --------------------------------------------------------------------------- 用例


def test_epoch_regression_rejected() -> None:
    router, _ = make_router(make_cfg(5))
    ack = router.apply(make_cfg(4))
    assert ack.ok is False
    assert ack.detail["router"] == "epoch-regression"
    ack = router.apply(make_cfg(5))  # 等值也拒
    assert ack.ok is False


def test_pose_retier_same_side() -> None:
    router, mocks = make_router(make_cfg(1, pose=("server", "c1")))
    ack = router.apply(make_cfg(2, pose=("server", "c2")))
    assert ack.ok and ack.detail["pose"] == DETAIL_RETIRED
    assert ack.applied_ms["pose"] < 500
    # pose_remote 未配置时跨到 server c2 属同端换档：winner 仍 server
    assert router._pose_winner == "server"


def test_pose_crossfade_client_to_server() -> None:
    """client→server：0x13 发出；采集线程并发喂数据 → 新端首帧后 +150ms 收敛；胜者=server。"""
    router, mocks = make_router(make_cfg(1, pose=("client", "c1")))
    remote = MockPoseBackend("c2")
    router.pose_remote = remote
    stop = threading.Event()

    def feeder():  # 模拟 camera 线程：apply 阻塞期间持续喂帧
        i = 0
        while not stop.is_set() and i < 60:
            ts = router.clock.now_ms()
            f = Frame(ts_ms=ts, frame_seq=i + 1, jpeg=b"", width=64, height=64)
            router.feed_frame(f)
            i += 1
            time.sleep(0.03)

    t = threading.Thread(target=feeder, daemon=True)
    t.start()
    try:
        ack = router.apply(make_cfg(2, pose=("server", "c2")))
    finally:
        stop.set()
        t.join(timeout=2)
    assert ack.detail["pose"] == DETAIL_CROSSFADED
    assert ack.applied_ms["pose"] < 800
    assert mocks["sync"].sent and mocks["sync"].sent[0][0] == "server"
    assert router._pose_winner == "server"
    assert router._pose_window_result is True
    assert mocks["pose_c1"].reset_count >= 1  # 败者清状态


def test_pose_migration_rollback_on_dead_remote() -> None:
    """新端 0 帧 → 800ms 硬上限 → 回滚胜者=old，ok=False，detail=rolled-back。"""
    router, mocks = make_router(make_cfg(1, pose=("client", "c1")))
    # remote 恒 None（死链路）：feed_frame 的 server 路径无产出
    router.pose_remote = MockPoseBackend("c2", det=False)
    ack = router.apply(make_cfg(2, pose=("server", "c2")))
    assert ack.ok is False
    assert ack.detail["pose"] == DETAIL_ROLLED_BACK
    assert router._pose_winner == "client"  # 回滚
    assert router.faults["pose_window_timeout"] == 1


def test_asr_resubscribe_cross_side() -> None:
    router, mocks = make_router(make_cfg(1, asr=("server", "paraformer-large-int8")))
    router.asr_remote = mocks["asr"]  # server 侧 close/open 走 asr_remote
    router.on_sentence_open()
    router.feed_audio(chunk(0), "speech")
    ack = router.apply(make_cfg(2, asr=("client", "zipformer-zh-14M-int8")))
    assert ack.ok and ack.detail["asr"] == DETAIL_RESUBSCRIBED
    assert mocks["asr"].close_count == 1  # 半切换收口
    # 新端惰性开：apply 只换引擎引用，下次句开才 open 新端（恰一次）
    router.on_sentence_open()
    assert mocks["asr_14m"].open_count == 1


def test_asr_model_swap_same_side() -> None:
    """C1/C2 下同端换档位不可表达（side 决定 tier）；直接驱动 _apply_asr 验证
    model-swapped 语义仍在（服务端未来换模型实例用）。"""
    router, mocks = make_router(make_cfg(1, asr=("server", "paraformer-large-int8")))
    router.asr_remote = mocks["asr"]
    router.on_sentence_open()  # 有在途句才会触发 close
    cfg = make_cfg(2, asr=("server", "paraformer-large-int8"))
    cfg.assignments["asr"].tier = "zipformer-zh-14M-int8"  # 绕过 schema 仅语义验证
    ms, detail = router._apply_asr(cfg)
    assert detail == DETAIL_MODEL_SWAPPED
    assert mocks["asr"].close_count == 1


def test_score_sentence_boundary_switch() -> None:
    router, mocks = make_router(make_cfg(1, score=("server", "laya-322M"),
                                         asr=("client", "zipformer-zh-14M-int8")))
    ack = router.apply(make_cfg(2, score=("client", "rubric"),
                                asr=("client", "zipformer-zh-14M-int8")))
    assert ack.ok and ack.detail["score"] == DETAIL_SENTENCE_BOUNDARY
    router.on_sentence_open()
    router.feed_audio(chunk(0), "speech")
    router.feed_audio(chunk(1), "speech")
    text = router.on_sentence_close()
    assert "字字" in text
    router.poll_score()
    assert mocks["scores"], "本地直调应立即产出"
    # 在途句用旧引擎（句边界生效）：本句=laya，下一句才 rubric
    assert mocks["scores"][0].engine == "laya-322M"
    assert mocks["scores"][0].sentence_id == 1


def test_fail_l3_namespace_and_local() -> None:
    router, mocks = make_router(make_cfg(1, pose=("server", "c1"),
                                         asr=("server", "paraformer-large-int8")))
    router.pose_remote = MockPoseBackend("c2")  # 挂 remote 才能证明 L3 不用远端
    stop = threading.Event()

    def feeder():
        i = 0
        while not stop.is_set() and i < 200:
            router.feed_frame(Frame(ts_ms=router.clock.now_ms(), frame_seq=i + 1,
                                    jpeg=b"", width=64, height=64))
            i += 1
            time.sleep(0.03)

    t = threading.Thread(target=feeder, daemon=True)
    t.start()
    try:
        ack = router.fail_l3()
        assert ack.ok is True, ack.detail
        assert ack.epoch == 0x8000_0000 | 2
        snap = router.snapshot()
        assert snap["branches"]["pose"] == {"backend": "client", "tier": "c0"}
        assert snap["branches"]["asr"] == {"backend": "client", "tier": "zipformer-zh-14M-int8"}
        assert snap["branches"]["score"] == {"backend": "client", "tier": "laya-322M"}
        # 恢复路径=普通 SET_PLACEMENT（决策器 epoch 超过 failover 合并值后继续单调）；
        # pose client→server 又是一次跨端迁移：feeder 线程并发喂数据驱动窗口收敛
        ack2 = router.apply(make_cfg(0x8000_0000 | 3, pose=("server", "c1")))
    finally:
        stop.set()
        t.join(timeout=2)
    assert ack2.ok is True
    assert router.snapshot()["branches"]["pose"] == {"backend": "server", "tier": "c1"}

def test_subtitle_flow_with_anchor_dedup() -> None:
    """feed_audio 端到端：mock ASR 增量 → 锚定 → on_subtitle。"""
    router, mocks = make_router(make_cfg(1, asr=("client", "zipformer-zh-14M-int8")))
    sid = router.on_sentence_open()
    assert sid == 1
    router.feed_audio(chunk(0, ts_ms=0), "speech")
    router.feed_audio(chunk(1, ts_ms=100), "speech")
    subs = mocks["subtitles"]
    assert len(subs) == 2
    assert subs[0][1] == "字" and subs[1][1] == "字字"
    assert all(s[2] is False for s in subs)
    router.on_sentence_close()
    final_subs = [s for s in mocks["subtitles"] if s[2]]
    assert final_subs and final_subs[0][1] == "字字"


def test_sid_never_resets_across_resubscribe() -> None:
    """server→client 改订阅（半切换收口）后 sid 严格 +1，零重置。"""
    router, mocks = make_router(make_cfg(1, asr=("server", "paraformer-large-int8")))
    s1 = router.on_sentence_open()
    router.on_sentence_close()
    ack = router.apply(make_cfg(2, asr=("client", "zipformer-zh-14M-int8")))
    assert ack.ok
    s2 = router.on_sentence_open()
    router.on_sentence_close()
    assert s2 > s1 >= 1  # 零重置
    assert s2 == s1 + 1


def test_repeated_final_dedup_by_dispatcher() -> None:
    router, mocks = make_router(make_cfg(1, score=("client", "rubric"),
                                         asr=("client", "zipformer-zh-14M-int8")))
    router.on_sentence_open()
    router.feed_audio(chunk(0), "speech")
    router.feed_audio(chunk(1), "speech")
    router.on_sentence_close()
    # 模拟重复 final 同 sid：手动再提交一次
    router.dispatcher.on_sentence_close(1, "字字", "default", 0.0)
    router.poll_score()
    assert len(mocks["scores"]) == 1  # 恰一次
    assert router.dispatcher.stats["dedup"] == 1


def test_short_sentence_not_scored() -> None:
    router, mocks = make_router(make_cfg(1, score=("client", "rubric"),
                                         asr=("client", "zipformer-zh-14M-int8")))
    router.on_sentence_open()
    router.feed_audio(chunk(0), "speech")  # "字" = 1 字 < 2
    router.on_sentence_close()
    router.poll_score()
    assert mocks["scores"] == []
    assert router.dispatcher.stats["skipped"] == 1


# ---------------------------------------------------------------- 句门装配等价性（on_audio_chunk 路径）

class ScriptedGate:
    """句门测试桩：按 {chunk_seq: "open"|"close"} 脚本吐事件（免 torch）。"""

    def __init__(self, script: dict[int, str]) -> None:
        self._script = script
        self.fed: list[int] = []

    def feed(self, c: AudioChunk):
        self.fed.append(c.seq)
        kind = self._script.get(c.seq)
        if kind is None:
            return None
        from types import SimpleNamespace
        return SimpleNamespace(kind=kind)


class VadRecordingASR:
    """远端 ASR 桩：记录每块喂入时的 vad_state（等价性断言）。"""

    def __init__(self) -> None:
        self.vad_seq: list[tuple[int, str]] = []
        self.opens = 0
        self.closes = 0
        self.vad_state = "silence"

    def open_sentence(self) -> int:
        self.opens += 1
        return 0

    def close_sentence(self) -> str:
        self.closes += 1
        return ""

    def transcribe(self, c: AudioChunk) -> list:
        self.vad_seq.append((c.seq, self.vad_state))
        return []


def test_on_audio_chunk_sentence_boundaries_equivalent_to_old_app_loop() -> None:
    """VAD open/close 经 router.on_audio_chunk 产生与原 app._audio_main
    等价的句边界序列；close 块仍按 speech 喂（原状态机时序）。"""
    gate = ScriptedGate({0: "open", 2: "close"})
    remote = VadRecordingASR()
    router, _ = make_router(make_cfg(1), asr_remote=remote, sentence_gate=gate)
    for seq in range(4):
        router.on_audio_chunk(chunk(seq))
    assert gate.fed == [0, 1, 2, 3]
    assert remote.opens == 1 and remote.closes == 1  # open@0 / close@2 恰各一次
    assert remote.vad_seq == [(0, "speech"), (1, "speech"), (2, "speech"), (3, "silence")]
    # 幂等：句已闭后再无 open/close 事件 → 不再开句
    router.on_audio_chunk(chunk(4))
    assert remote.opens == 1 and remote.closes == 1


def test_pose_local_kpts_upload_policy_by_tier() -> None:
    """L2 本地档（c1@client）关键点上行；L3（c0 本地渲染）不上行；
    server 侧姿态不经此出口（远端帧不产生本地上行）。"""
    f = Frame(ts_ms=0.0, frame_seq=7, jpeg=b"", width=64, height=64)
    ups_l2: list[tuple[int, str]] = []
    router_l2, _ = make_router(make_cfg(1, pose=("client", "c1")),
                               kpts_uplink=lambda kp, tier, ms: ups_l2.append((kp.frame_seq, tier)))
    router_l2.feed_frame(f)
    assert ups_l2 == [(7, "c1")]

    ups_l3: list[tuple[int, str]] = []
    router_l3, _ = make_router(make_cfg(2, pose=("client", "c0")),
                               kpts_uplink=lambda kp, tier, ms: ups_l3.append((kp.frame_seq, tier)))
    router_l3.feed_frame(f)
    assert ups_l3 == []  # c0 本地渲染：关键点不上行

    ups_srv: list[tuple[int, str]] = []
    router_srv, _ = make_router(make_cfg(3, pose=("server", "c2")),
                                kpts_uplink=lambda kp, tier, ms: ups_srv.append((kp.frame_seq, tier)))
    router_srv.feed_frame(f)
    assert ups_srv == []  # 姿态在 server：无本地关键点可上行
