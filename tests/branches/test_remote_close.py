"""远端收句契约（asr=server）：VAD 收口只发 EOS 不提交评分，final 回流后补提交。
回归：曾立即按空文本提交 → dispatcher 丢弃 → asr=server 永远无评分、字幕不收口。"""

from __future__ import annotations

from types import SimpleNamespace

from client.backends_remote.stubs import RemoteASRBackend
from client.router.branch_router import BranchRouter
from common.schema.messages import MsgType
from common.schema.placement import Assignment, PlacementConfig, Reason
from common.util.clock import MonoClock


class _FakeLink:
    """AUDIO_UP/EOS 记录器；EOS 时同步回注 ASR_FINAL_DOWN（模拟 server 冲刷回流）。"""

    def __init__(self):
        self.on_message = None
        self.sent: list[dict] = []

    def send_audio_up(self, sid, payload, vad=None, pcm_ms=0, eos=False):
        self.sent.append({"sid": sid, "vad": vad, "eos": eos, "len": len(payload)})
        if eos and self.on_message is not None:
            self.on_message(SimpleNamespace(type=MsgType.ASR_FINAL_DOWN,
                                            payload="你好考官".encode(),
                                            ref=sid, ts_ms=1000.0))
        return True


class _FakeDisp:
    def __init__(self):
        self.calls: list[tuple] = []

    def on_sentence_close(self, sid, text, rid, ts):
        self.calls.append((sid, text, rid, ts))

    def poll(self, timeout_s=0.0):
        return []


class _FakeSmoother:
    alpha = 0.35

    def feed(self, kp):
        return kp


class _FakeCrossfade:
    def begin(self, *a, **k):
        return None


def _router() -> tuple[BranchRouter, _FakeLink, _FakeDisp]:
    placement = PlacementConfig(
        epoch=1, tier="L2",
        assignments={
            "pose": Assignment(side="client", tier="c1", params={"fps": 30}),
            "asr": Assignment(side="server", tier="paraformer-large-int8"),
            "score": Assignment(side="client", tier="laya-322M"),
        },
        reason=Reason.EV_PERIODIC, origin_ts_ms=0.0)
    link = _FakeLink()
    disp = _FakeDisp()
    router = BranchRouter(
        placement, clock=MonoClock(),
        pose_local={}, pose_remote=SimpleNamespace(tier="c2"),
        asr_local={}, asr_remote=None,
        smoother=_FakeSmoother(), crossfade=_FakeCrossfade(),
        action_rules=None, dispatcher=disp,
        sync_sender=None, rubric_provider=lambda: "civil_v1",
        score_client_async_submit=None,
        on_subtitle=None, on_pose=None, on_action=None, on_status=None,
        kpts_uplink=None)
    router.asr_remote = RemoteASRBackend("paraformer-large-int8", link,
                                         sid_provider=router.on_sentence_open)
    return router, link, disp


def _chunk() -> SimpleNamespace:
    return SimpleNamespace(payload=b"\x01" * 3200, pcm_ms=100.0)


def test_remote_close_defers_dispatch_until_final():
    """收口不按空文本提交；final 回流后 poll_score 补提交真文本。"""
    router, link, disp = _router()
    router.on_sentence_open()
    router.feed_audio(_chunk(), "speech")
    assert link.sent and link.sent[-1]["vad"] == "speech"  # 音频上行通路
    router.feed_audio(_chunk(), "silence")  # 末块仍按 speech 喂（close 块不丢）
    text = router.on_sentence_close()
    assert link.sent[-1]["eos"] is True
    assert text == ""  # EOS 即收，final 尚未回流
    assert disp.calls == []  # 不按空文本提交（回归点：曾提交空串被丢弃）
    assert 1 in router._awaiting_final
    router.feed_audio(_chunk(), "silence")  # 尾块：transcribe 排空 inbox → final 路由
    assert 1 not in router._awaiting_final
    results = router.poll_score()
    assert results == []
    assert disp.calls == [(1, "你好考官", "civil_v1", disp.calls[0][3])]
    assert router._awaiting_final == {}


def test_remote_no_final_no_dispatch():
    """server 无响应（无 final 回流）：不入评分队列，等待态保留不误串句。"""
    router, link, disp = _router()
    link.on_message = None  # server 静默
    router.on_sentence_open()
    router.feed_audio(_chunk(), "speech")
    router.on_sentence_close()
    router.poll_score()
    assert disp.calls == [] and 1 in router._awaiting_final
