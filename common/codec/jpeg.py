"""JPEG 编解码（cv2 仅此一处封装；禁 opencv-python，仅 opencv-contrib）。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .keypoints import CodecError


@dataclass(frozen=True, slots=True)
class JpegPreset:
    width: int
    height: int
    quality: int


PRESET_FULL = JpegPreset(640, 480, 70)  # 锚点 45.6KB/帧（smoke 实测），30fps≈10.9 Mbps
PRESET_HALF = JpegPreset(320, 240, 70)  # 锚点 17.8KB/帧，15fps≈2.1 Mbps（半分辨率联动预设）


def encode_jpeg(frame_bgr: np.ndarray, quality: int = 70) -> bytes:
    """cv2.imencode('.jpg', …, [IMWRITE_JPEG_QUALITY, quality])；非 3 通道 → ValueError。"""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"encode_jpeg expects BGR (H, W, 3), got shape {frame_bgr.shape}")
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise CodecError("cv2.imencode failed")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    """cv2.imdecode → BGR uint8；坏流 → CodecError。"""
    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise CodecError("cv2.imdecode failed: invalid JPEG stream")
    return arr
