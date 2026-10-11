"""T5 验收：Opus 往返 SNR≥20dB（互相关对齐后）、包数/码率锚点、flush 幂等清空、空输入。"""

from __future__ import annotations

import numpy as np
import pytest

from common.codec import CodecError, OpusDecoder, OpusEncoder


def _sine_1s(rate: int = 16000, freq: float = 220.0) -> np.ndarray:
    t = np.linspace(0, 1.0, rate, endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 8000).astype("<i2")


def _snr_db(x: np.ndarray, y: np.ndarray) -> float:
    """对齐后 SNR：Opus 编码 lookahead + 重采样引入 ~2ms 级时移，直接逐点比较会全错位。
    FFT 互相关找最优 lag（±半窗），在重叠段按计划公式 10·log10(‖x‖²/‖x-y‖²) 计算。"""
    n = 1 << 17
    X = np.fft.rfft(x.astype(np.float64), n)
    Y = np.fft.rfft(y.astype(np.float64), n)
    corr = np.fft.irfft(X * np.conj(Y), n)
    lag = int(np.argmax(corr))
    if lag > n // 2:
        lag -= n
    a = x[max(0, lag): min(len(x), len(y) + lag)]
    b = y[max(0, -lag): max(0, -lag) + len(a)]
    err = a.astype(np.float64) - b.astype(np.float64)
    if not np.any(err):
        return float("inf")
    return float(10 * np.log10(np.sum(a.astype(np.float64) ** 2) / np.sum(err**2)))


def test_roundtrip_snr_and_anchors() -> None:
    pcm = _sine_1s()
    enc, dec = OpusEncoder(), OpusDecoder()
    packets = enc.encode(pcm.tobytes())
    assert 45 <= len(packets) <= 55, len(packets)  # 1s@20ms → ~50 包
    total_bytes = sum(len(p) for p in packets)
    bps = total_bytes / 1.0  # 1s 音频
    assert 2500 <= bps <= 3500, bps  # 码率锚点 24kbps ≈ 3000 B/s
    out = np.frombuffer(dec.decode(packets), dtype="<i2")
    assert len(out) > 15000  # 1s@16k 量级（重采样边界允许少量出入）
    assert _snr_db(pcm, out) >= 20.0


def test_partial_chunks_same_result() -> None:
    pcm = _sine_1s()
    enc = OpusEncoder()
    packets: list[bytes] = []
    for i in range(0, len(pcm), 1600):  # 100ms 块（非 20ms 整数倍残段走缓存）
        packets.extend(enc.encode(pcm[i:i + 1600].tobytes()))
    packets.extend(enc.flush())
    assert 45 <= len(packets) <= 60
    out = np.frombuffer(OpusDecoder().decode(packets), dtype="<i2")
    assert _snr_db(pcm, out) >= 20.0


def test_flush_clears_pending_and_idempotent() -> None:
    enc = OpusEncoder()
    pcm = _sine_1s(16000, 440.0)[:7000]  # 21.875 个 20ms 帧 → 残段缓存
    packets = enc.encode(pcm.tobytes())
    tail = enc.flush()
    assert tail  # 残段被补齐发出
    assert enc.flush() == []  # 再 flush 幂等无产出
    with pytest.raises(CodecError):
        enc.encode(pcm.tobytes())  # flush 后编码器已关闭


def test_decode_empty_packets() -> None:
    assert OpusDecoder().decode([]) == b""


def test_encoder_rejects_bad_rate() -> None:
    with pytest.raises(Exception):
        OpusEncoder(sample_rate=0)  # libopus 拒绝非法采样率
