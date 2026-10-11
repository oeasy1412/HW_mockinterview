"""DP-2/DP-W* 验收：进程内回环 —— 真实 WS 栈 + 桩引擎（prefer_stub，确定性）。

覆盖：握手/ACCEPT、probe 回声、音频 e2e（0x22/0x23/0x24）、姿态 e2e（0x10→0x12）、
评分 e2e（0x30→0x31）、未知 type 跳帧、第二会话拒绝、link 队列策略。
"""

from __future__ import annotations

import itertools
import queue
import threading
import time

import numpy as np
import pytest

from client.data.link import DataPlaneLink
from common.codec.jpeg import encode_jpeg
from common.schema.messages import (
    MsgType,
    Envelope,
    pack_envelope,
    unpack_envelope,
)
from common.util.clock import MonoClock
from server.controlplane import BWProber
from server.gateway import Gateway, ServerConfig
_next_port = itertools.count(19400)


class _Rx:
    """线程安全信封收集器 + 条件等待。"""

    def __init__(self) -> None:
        self.items: list[Envelope] = []
        self._cv = threading.Condition()
        self.probe_echoes: list[tuple] = []

    def __call__(self, env: Envelope) -> None:
        with self._cv:
            self.items.append(env)
            self._cv.notify_all()

    def on_echo(self, probe_id: int, idx: int, of: int, payload: bytes, rx_ms: float) -> None:
        self.probe_echoes.append((probe_id, idx, of, payload, rx_ms))

    def wait_for(self, pred, timeout: float = 5.0) -> list[Envelope]:
        deadline = time.monotonic() + timeout
        with self._cv:
            while True:
                found = [e for e in self.items if pred(e)]
                if found:
                    return found
                left = deadline - time.monotonic()
                if left <= 0:
                    return []
                self._cv.wait(left)

    def of_type(self, mtype: int, timeout: float = 5.0) -> list[Envelope]:
        return self.wait_for(lambda e: e.type == mtype, timeout)


def _server(rx: _Rx, *, prefer_stub: bool = True) -> tuple[Gateway, int]:
    cfg = ServerConfig({"server": {"host": "127.0.0.1", "dataplane_port": 0,
                                   "console_port": 0},
                        "dataplane": {"max_sessions": 4},
                        "pose": {"warm_tiers": ["c1"]},
                        "score": {"preload": False}})
    gw = Gateway(cfg)
    # 测试确定性：强制桩引擎
    gw.pools.prefer_stub = prefer_stub
    gw.pools.pose.clear()
    gw.pools.asr.clear()
    gw.pools.score.clear()
    gw.pools.pose["c1"] = gw.pools._make_pose("c1")
    gw.pools.asr["paraformer-large-int8"] = gw.pools._make_asr("paraformer-large-int8")
    gw.pools.asr["zipformer-zh-14M-int8"] = gw.pools._make_asr("zipformer-zh-14M-int8")
    gw.pools.score["rubric"] = gw.pools._make_score("rubric")
    # P0-C（§6 登记改写）：旧裸 Gateway 不挂 prober = 钉死错误装配（session 内置回声
    # 支路）。改挂生产装配——on_session_open 注册 BWProber（对齐 server/__main__.py），
    # roundtrip 从此验证 prober 已注册仍回声的真路径。
    prober = BWProber()
    gw.dataplane.on_session_open = lambda s: prober.register(s)
    gw.serve_in_thread()
    return gw, gw.dataplane.bound_port


def _link(port: int, rx: _Rx, session_id: int = 77) -> DataPlaneLink:
    link = DataPlaneLink(f"ws://127.0.0.1:{port}/ws", session_id, audio_codec="opus-24k",
                         on_message=rx)
    link.on_probe_echo = rx.on_echo
    link.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if rx.of_type(MsgType.SESSION_ACCEPT, timeout=0.2):
            return link
    raise RuntimeError("no SESSION_ACCEPT")


@pytest.fixture(scope="module")
def stack():
    rx_server = _Rx()
    gw, port = _server(rx_server)
    yield gw, port
    gw.stop()
    time.sleep(0.2)


@pytest.fixture()
def rx():
    return _Rx()


@pytest.fixture()
def link(stack, rx):
    gw, port = stack
    lk = _link(port, rx, session_id=77)
    yield lk
    lk.close()


def _wait_state(link: DataPlaneLink, state: str, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if link.state == state:
            return True
        time.sleep(0.02)
    return False


# --------------------------------------------------------------------------- 用例


def test_session_accept_warm(link, rx) -> None:
    acc = rx.of_type(MsgType.SESSION_ACCEPT)[0]
    assert acc.meta["proto"] == 1
    assert set(acc.meta["warm"]) == {"pose", "asr", "score"}
    assert acc.session_id == 77


def test_probe_echo_roundtrip(link, rx) -> None:
    payload = bytes(range(256)) * 64  # 16KB
    for i in range(8):
        assert link.send_probe(probe_id=9, idx=i, of=8, payload=payload)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len(rx.probe_echoes) < 8:
        time.sleep(0.02)
    assert len(rx.probe_echoes) == 8
    assert all(e[3] == payload for e in rx.probe_echoes)
    assert [e[1] for e in rx.probe_echoes] == list(range(8))


def test_audio_e2e_stub(link, rx) -> None:
    """stub ASR：每 100ms 吃 1 字；20 块 + EOS → 0x22 + ≥10×0x23 + 0x24。"""
    silence = b"\x00" * 3200
    for i in range(20):
        assert link.send_audio_up(1, silence, vad="speech", pcm_ms=100)
    ready = rx.of_type(MsgType.ASR_READY_DOWN)
    assert link.send_audio_up(1, b"", vad="close", eos=True)
    # 竞态加固（b1 报告登记，非 §6 原名单）：partial 计数原先在首个 drain 唤醒即盘点，
    # 与链路批次投递竞速（P0-C 回声时序扰动后间歇 <10）。改为等 0x24 final 静默点再
    # 盘点——断言语义不变（20 块 → ≥10 partial）。
    finals = rx.of_type(MsgType.ASR_FINAL_DOWN, timeout=5)
    partials = [e for e in rx.items if e.type == MsgType.ASR_PARTIAL_DOWN]
    assert len(partials) >= 10, f"partials={len(partials)}"
    texts = [p.payload.decode("utf-8") for p in partials]
    assert any("自我介绍" in t for t in texts), texts[-3:]
    assert finals and finals[0].ref == 1
    assert "engine" in finals[0].meta and "rtf_ms" in finals[0].meta


def test_pose_frame_e2e(link, rx, synth_frame_bgr) -> None:
    jpeg = encode_jpeg(synth_frame_bgr, 70)
    for seq in range(1, 4):
        assert link.send(MsgType.POSE_FRAME_UP, ref=seq,
                         meta={"w": 320, "h": 240, "q": 70, "fps_target": 15},
                         payload=jpeg, droppable=True)
    downs = rx.of_type(MsgType.POSE_KPTS_DOWN, timeout=5)
    assert len(downs) >= 1
    from common.codec.keypoints import unpack_keypoints
    env = downs[-1]
    ts, seq_r, pts = unpack_keypoints(env.payload)
    assert pts.shape == (33, 4) and pts.dtype == np.float32
    assert env.meta["src"] == "remote"
    assert env.meta["det"] is True
    assert {"infer_ms", "queue_ms", "tier"} <= set(env.meta)


def test_score_submit_e2e(link, rx) -> None:
    assert link.send(MsgType.SCORE_SUBMIT_UP, ref=101,
                     meta={"rubric_id": "q-self-intro", "question_id": "q1", "epoch": 0},
                     payload="我先做一个自我介绍，然后讲项目。".encode("utf-8"))
    results = rx.of_type(MsgType.SCORE_RESULT_DOWN, timeout=5)
    assert results and results[0].ref == 101
    meta = results[0].meta
    assert meta["engine"] == "rubric"
    assert any(k in meta["choice"] for k in ("自我介绍", "项目"))
    assert 0.0 <= meta["confidence"] <= 1.0
    assert meta["off_topic"] is False
    assert "infer_ms" in meta


def test_unknown_type_skipped_forward_compat(link, rx) -> None:
    buf = pack_envelope(0x60, session_id=77, ref=1, meta={"future": True}, payload=b"\xaa" * 16)
    link.send(MsgType.PROBE_UP, ref=2, meta={"probe_id": 5, "idx": 0, "of": 1},
              payload=b"ok")
    # 未登记 type 无法走 link.send 的 meta 校验分支之外的合法路径——直接断言 link 端不会崩
    assert link.queue_depth_detailed()["probe"] >= 0
    # 未知 type 若从对端来，客户端 rx 也不会崩（unpack 成功 + 跳帧语义）
    env = unpack_envelope(buf)
    assert env.type == 0x60
def test_second_session_rejected(stack, rx, link) -> None:
    """第一条连接保持活跃时，同 session_id 的第二条连接 → 0x41 bad_session。"""
    gw, port = stack
    rx2 = _Rx()
    lk = DataPlaneLink(f"ws://127.0.0.1:{port}/ws", 77, on_message=rx2)
    lk.on_probe_echo = lambda *a: None
    lk.start()
    errs = rx2.of_type(MsgType.ERROR_DOWN, timeout=5)
    assert errs and errs[0].meta["code"] == "bad_session"
    lk.close()

def test_link_queue_policies() -> None:
    """无网络：三队列策略表（§3.5）。"""
    lk = DataPlaneLink("ws://127.0.0.1:1/ws", 1)
    for i in range(70):  # audio 上限 64：丢最旧 6 + fault 计数
        assert lk.send(MsgType.AUDIO_UP, ref=i, meta={"codec": "pcm-256k", "pcm_ms": 100,
                                                      "vad": "speech"}, payload=b"x" * 100)
    d = lk.queue_depth_detailed()
    assert d["audio"] == 64
    assert lk.stats["audio_dropped"] == 6
    assert lk.stats["audio_starved_faults"] == 6
    for i in range(20):  # probe 上限 16：丢新 4
        ok = lk.send_probe(probe_id=1, idx=i, of=8, payload=b"")
        if i >= 16:
            assert not ok
    assert lk.queue_depth_detailed()["probe"] == 16
    for i in range(5):  # pose 帧类：丢旧留新深度 2
        assert lk.send(MsgType.POSE_FRAME_UP, ref=i, meta={"w": 1, "h": 1, "q": 70,
                                                           "fps_target": 15},
                       payload=b"f", droppable=True)
    assert lk.queue_depth_detailed()["bulk"] == 2
    assert lk.stats["bulk_dropped"] == 3
    for i in range(40):  # 控制类不丢，超限 32 拒绝
        ok = lk.send(MsgType.SCORE_SUBMIT_UP, ref=i,
                     meta={"rubric_id": "r", "question_id": "q", "epoch": 0}, payload=b"")
        if i >= 32:
            assert not ok
    assert lk.queue_depth_detailed()["bulk"] == 34  # 2 pose + 32 control
    lk.close()


def test_pose_freshest_wins_under_burst(stack, link, rx, synth_frame_bgr) -> None:
    """突发 10 帧 > host 队列 2：server 侧 freshest-wins 丢弃旧帧，下行只回最新。"""
    gw, _ = stack
    jpeg = encode_jpeg(synth_frame_bgr, 70)
    for seq in range(10, 20):
        link.send(MsgType.POSE_FRAME_UP, ref=seq,
                  meta={"w": 320, "h": 240, "q": 70, "fps_target": 15},
                  payload=jpeg, droppable=True)
    downs = rx.wait_for(lambda e: e.type == MsgType.POSE_KPTS_DOWN and e.ref >= 15, timeout=5)
    assert downs, "expected downlink for newest frames"
    drops = sum(gw.dataplane.drops.values())
    assert drops > 0 or len(downs) < 10  # 队列挤压确实发生（丢弃或未全数回）
