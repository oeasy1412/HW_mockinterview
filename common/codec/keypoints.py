"""关键点线格式：16B 头（magic/ver/dtype/seq/ts）+ 33×4 浮点载荷。"""

from __future__ import annotations

import struct

import numpy as np

from ..backends.types import validate_keypoints

KEYPOINT_COUNT, KEYPOINT_CHANNELS = 33, 4
_HEADER = struct.Struct("<2sBBId")  # magic b"KP" | ver=1 | dtype(0=f32,1=f16) | frame_seq u32 | ts_ms f64
_MAGIC = b"KP"
_VER = 1
_PAYLOAD_BYTES = KEYPOINT_COUNT * KEYPOINT_CHANNELS * 4
WIRE_BYTES_F32 = _HEADER.size + _PAYLOAD_BYTES  # 16+528 = 544 B/帧（0.131 Mbps@30fps；锚点 0.127 为裸 528B，头 16B 为帧序/时间戳代价，已记录）
_HALF_UNPACK_BYTES = KEYPOINT_COUNT * KEYPOINT_CHANNELS * 2  # 264


class CodecError(ValueError):
    """编解码线格式错误。"""


def pack_keypoints(ts_ms: float, frame_seq: int, pts: np.ndarray, *, half: bool = False) -> bytes:
    """pack 前 validate_keypoints；half=True 走 float16（带宽实验档，默认关）。
    非法 dtype/shape → ValueError。"""
    validate_keypoints(pts)
    dtype = 1 if half else 0
    head = _HEADER.pack(_MAGIC, _VER, dtype, frame_seq & 0xFFFFFFFF, float(ts_ms))
    if half:
        body = pts.astype(np.float16).tobytes()
    else:
        body = pts.astype(np.float32, copy=False).tobytes()
    return head + body


def unpack_keypoints(buf: bytes) -> tuple[float, int, np.ndarray]:
    """→ (ts_ms, frame_seq, pts float32 (33,4))；magic/ver/长度错 → CodecError。"""
    if len(buf) < _HEADER.size:
        raise CodecError(f"keypoints buffer too short: {len(buf)} < {_HEADER.size}")
    magic, ver, dtype, frame_seq, ts_ms = _HEADER.unpack_from(buf, 0)
    if magic != _MAGIC:
        raise CodecError(f"bad magic {magic!r}")
    if ver != _VER:
        raise CodecError(f"unsupported ver {ver}")
    if dtype == 0:
        need = _HEADER.size + _PAYLOAD_BYTES
        if len(buf) != need:
            raise CodecError(f"f32 payload length mismatch: {len(buf)} != {need}")
        pts = np.frombuffer(buf, dtype="<f4", count=KEYPOINT_COUNT * KEYPOINT_CHANNELS,
                            offset=_HEADER.size).reshape(KEYPOINT_COUNT, KEYPOINT_CHANNELS)
        return ts_ms, frame_seq, pts.astype(np.float32, copy=True)
    if dtype == 1:
        need = _HEADER.size + _HALF_UNPACK_BYTES
        if len(buf) != need:
            raise CodecError(f"f16 payload length mismatch: {len(buf)} != {need}")
        pts16 = np.frombuffer(buf, dtype="<f2", count=KEYPOINT_COUNT * KEYPOINT_CHANNELS,
                              offset=_HEADER.size).reshape(KEYPOINT_COUNT, KEYPOINT_CHANNELS)
        return ts_ms, frame_seq, pts16.astype(np.float32)
    raise CodecError(f"unknown dtype code {dtype}")
