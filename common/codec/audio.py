"""Opus 编解码（PyAV 选型，§T5：wheel 自带 FFmpeg DLL 免手工放置；回退 opuslib 见计划）。

16k mono s16le PCM ↔ Opus 24kbps，20ms/包。
"""

from __future__ import annotations

from typing import Sequence

import av
import numpy as np

from .keypoints import CodecError

OPUS_ANCHOR = {"bps": 24000, "bytes_per_s": 3000.0, "bytes_per_frame20ms": 60.0}  # 成本模型 C_ij 锚点同源


class OpusEncoder:
    """s16le PCM → Opus 包序列。libopus 只收 fltp：手动 s16→fltp（免 resampler 状态）。
    非 20ms 整数倍的残段缓存到 _pending，flush 时零填充补齐。"""

    def __init__(self, sample_rate: int = 16000, bitrate_bps: int = 24000, frame_ms: int = 20) -> None:
        self._sample_rate = sample_rate
        self._frame_samples = sample_rate * frame_ms // 1000  # 20ms = 320 样本@16k
        self._codec = av.CodecContext.create("libopus", "w")
        self._codec.sample_rate = sample_rate
        self._codec.bit_rate = bitrate_bps
        self._codec.format = "fltp"
        self._codec.layout = "mono"
        self._codec.open()
        self._pending = bytearray()
        self._pts = 0
        self._flushed = False

    def encode(self, pcm_s16le: bytes) -> list[bytes]:
        """追加输入并按 20ms 对齐切片编码 → Opus 包序列（20ms/包 ≈60B@24kbps）。
        flush 之后再 encode → CodecError（编码器已关闭）。"""
        if self._flushed:
            raise CodecError("OpusEncoder already flushed")
        self._pending.extend(pcm_s16le)
        out: list[bytes] = []
        nbytes = self._frame_samples * 2
        while len(self._pending) >= nbytes:
            chunk = bytes(self._pending[:nbytes])
            del self._pending[:nbytes]
            out.extend(self._encode_chunk(chunk))
        return out

    def flush(self) -> list[bytes]:
        """零填充补齐残段并编码，随后冲刷编码器；清空缓存。幂等：再次 flush 返回 []。"""
        if self._flushed:
            return []
        out: list[bytes] = []
        nbytes = self._frame_samples * 2
        if self._pending:
            self._pending.extend(b"\x00" * (nbytes - len(self._pending)))
            chunk = bytes(self._pending)
            self._pending.clear()
            out.extend(self._encode_chunk(chunk))
        out.extend(bytes(p) for p in self._codec.encode(None))
        self._flushed = True
        return out

    def _encode_chunk(self, pcm20ms: bytes) -> list[bytes]:
        samples = np.frombuffer(pcm20ms, dtype="<i2").astype(np.float32) / 32768.0
        frame = av.AudioFrame.from_ndarray(
            samples.reshape(1, -1), format="fltp", layout="mono"
        )
        frame.sample_rate = self._sample_rate
        frame.pts = self._pts
        self._pts += samples.size
        return [bytes(p) for p in self._codec.encode(frame)]


class OpusDecoder:
    """Opus 包序列 → s16le PCM（16k mono）。libopus 恒解 48k，经 AudioResampler 回 16k s16。"""

    def __init__(self, sample_rate: int = 16000) -> None:
        self._target_rate = sample_rate
        self._codec = av.CodecContext.create("libopus", "r")
        self._codec.open()
        self._resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)

    def decode(self, packets: Sequence[bytes]) -> bytes:
        """解码并重采样拼接 → s16le PCM。空列表 → 空字节。"""
        if not packets:
            return b""
        out = bytearray()
        for raw in packets:
            for frame in self._codec.decode(av.Packet(bytes(raw))):
                for resampled in self._resampler.resample(frame):
                    arr = resampled.to_ndarray()  # s16 packed → (1, n) int16
                    out.extend(arr.reshape(-1).astype("<i2", copy=False).tobytes())
        for resampled in self._resampler.resample(None):  # 冲刷重采样器残段
            arr = resampled.to_ndarray()
            out.extend(arr.reshape(-1).astype("<i2", copy=False).tobytes())
        return bytes(out)
