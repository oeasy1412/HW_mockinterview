"""VAD 验收：合成 PCM 驱动 SentenceGate 状态机（能量路径，确定性）+ SileroVAD 真模型冒烟。"""

from __future__ import annotations

import math
import wave

import numpy as np
import pytest

from client.capture.vad import (
    CHUNK_BYTES,
    SAMPLE_RATE,
    SentenceGate,
    SileroVAD,
    VadEvent,
    stream_events,
)
from common.backends.types import AudioChunk
from common.util.config import resolve_repo_path

RATE = 16000
CHUNK_SAMPLES = 1600  # 100ms
WINDOW_BYTES = 512 * 2  # 512 样本 s16le


def _chunk(payload: bytes, i: int, ts_ms: float) -> AudioChunk:
    return AudioChunk(ts_ms=ts_ms, seq=i, payload=payload, codec="pcm", pcm_ms=100.0)


def _sine(freq: float = 440.0, amp: float = 0.3) -> bytes:
    t = np.arange(CHUNK_SAMPLES) / RATE
    x = amp * np.sin(2.0 * math.pi * freq * t)
    return (x * 32767.0).astype("<i2").tobytes()


SINE = _sine()
SILENCE = b"\x00" * CHUNK_BYTES


class _Feed:
    """顺序喂块驱动器：ts_ms 每 100ms 步进。"""

    def __init__(self, gate: SentenceGate) -> None:
        self.gate = gate
        self.t = 0.0
        self.i = 0

    def feed(self, payload: bytes) -> VadEvent | None:
        ev = self.gate.feed(_chunk(payload, self.i + 1, self.t))
        self.i += 1
        self.t += 100.0
        return ev


# ---------------------------------------------------------------- 状态机（能量路径）


def test_open_after_three_consecutive_voiced_chunks() -> None:
    d = _Feed(SentenceGate())
    assert d.feed(SINE) is None
    assert d.feed(SINE) is None
    ev = d.feed(SINE)
    assert ev is not None
    assert ev == VadEvent("open", 1, 200.0)  # 第 3 连续有声块触发；首个 sid=1


def test_non_consecutive_voiced_does_not_open() -> None:
    d = _Feed(SentenceGate())
    for _ in range(3):  # 有-静-有-静-有-静：连续性反复被打断
        assert d.feed(SINE) is None
        assert d.feed(SILENCE) is None
    assert d.feed(SINE) is None  # 只凑出 1 连续


def test_close_after_seven_of_eight_silent_window() -> None:
    """收口滑窗：开口态近 8 块中 ≥7 块静音 → 收口（说完 ~0.8s 出分尾静音）。"""
    d = _Feed(SentenceGate())
    for _ in range(3):
        d.feed(SINE)  # open@200
    for _ in range(7):
        assert d.feed(SILENCE) is None  # 滑窗未满 8 块
    ev = d.feed(SILENCE)
    assert ev == VadEvent("close", 1, 1000.0)  # open@200 + 8×100ms 滑窗满


def test_single_transient_voiced_does_not_block_close() -> None:
    """抗瞬声：尾静音窗口内夹 1 块瞬声（呼吸/碰键盘）不阻断收口。"""
    d = _Feed(SentenceGate())
    for _ in range(3):
        d.feed(SINE)  # open@200
    assert d.feed(SILENCE) is None   # ts=300
    assert d.feed(SILENCE) is None   # ts=400
    assert d.feed(SILENCE) is None   # ts=500
    assert d.feed(SINE) is None      # ts=600 瞬声：不清零收口计数
    for _ in range(3):
        assert d.feed(SILENCE) is None  # ts=700/800/900
    ev = d.feed(SILENCE)             # ts=1000 滑窗满：7/8 静音 → 收口
    assert ev == VadEvent("close", 1, 1000.0)


def test_active_speech_keeps_sentence_open() -> None:
    """持续说话：滑窗内静音不足，永不触发尾静音收口（20s 强制收口另行兜底）。"""
    d = _Feed(SentenceGate())
    for _ in range(3):
        d.feed(SINE)
    for _ in range(20):
        assert d.feed(SINE) is None  # 持续有声不收口


def test_sentence_id_increments_on_reopen() -> None:
    d = _Feed(SentenceGate())
    for _ in range(3):
        d.feed(SINE)
    for _ in range(8):
        d.feed(SILENCE)  # 滑窗满 → close sid=1
    assert d.feed(SINE) is None
    assert d.feed(SINE) is None
    ev = d.feed(SINE)
    assert ev == VadEvent("open", 2, 1300.0)  # 第二句 sid=2（连续递增）


def test_force_close_after_20s() -> None:
    gate = SentenceGate()
    assert gate.feed(_chunk(SINE, 1, 0.0)) is None
    assert gate.feed(_chunk(SINE, 2, 100.0)) is None
    assert gate.feed(_chunk(SINE, 3, 200.0)) == VadEvent("open", 1, 200.0)
    # 手工 ts 跳变：open@200 起，20000ms 整不收（严格大于）
    assert gate.feed(_chunk(SINE, 4, 20200.0)) is None
    ev = gate.feed(_chunk(SINE, 5, 20300.0))
    assert ev == VadEvent("close", 1, 20300.0)  # 20100ms > 20s 强制收口
    # 收口后句号继续递增
    assert gate.feed(_chunk(SINE, 6, 20400.0)) is None
    assert gate.feed(_chunk(SINE, 7, 20500.0)) is None
    assert gate.feed(_chunk(SINE, 8, 20600.0)) == VadEvent("open", 2, 20600.0)


def test_silence_never_opens() -> None:
    d = _Feed(SentenceGate())
    for _ in range(30):
        assert d.feed(SILENCE) is None

# ---------------------------------------------------------------- SileroVAD 真模型冒烟


def _load_wav() -> bytes:
    path = resolve_repo_path("models/asr_paraformer/0.wav")
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2
        return w.readframes(w.getnframes())


def test_silero_real_model_speech_majority_voiced() -> None:
    """真模型：语音密集段显著有声，前导静音不误触发（全段口径 0.53 不成立，故不采用）。"""
    vad = SileroVAD()
    pcm = _load_wav()[: RATE * 3 * 2]
    ratios = []
    for s in range(3):
        seg = pcm[s * RATE * 2:(s + 1) * RATE * 2]
        voiced = total = 0
        for off in range(0, len(seg) - WINDOW_BYTES + 1, WINDOW_BYTES):
            win = np.frombuffer(seg[off:off + WINDOW_BYTES], dtype="<i2")
            total += 1
            voiced += vad.prob(win.astype(np.float32) / 32768.0) > 0.5
        ratios.append(voiced / total)
    assert max(ratios) > 0.8  # 前 3s 内存在语音密集段（实测第 2 秒≈0.97）
    assert ratios[0] < 0.5  # 前导静音段不误触发（实测≈0.29）


def test_silero_real_model_silence_all_silent() -> None:
    vad = SileroVAD()  # 独立实例：不受 speech 用例的 RNN 状态影响
    win = np.zeros(512, dtype=np.float32)
    voiced = sum(vad.prob(win) > 0.5 for _ in range(10))
    assert voiced == 0
