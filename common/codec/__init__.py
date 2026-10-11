"""common.codec — JPEG / 关键点线格式 / Opus 编解码（9000 载荷与 client 采集共用）。"""

from .audio import OPUS_ANCHOR, OpusDecoder, OpusEncoder
from .jpeg import PRESET_FULL, PRESET_HALF, JpegPreset, decode_jpeg, encode_jpeg
from .keypoints import (
    KEYPOINT_CHANNELS,
    KEYPOINT_COUNT,
    WIRE_BYTES_F32,
    CodecError,
    pack_keypoints,
    unpack_keypoints,
)

__all__ = [
    "JpegPreset", "PRESET_FULL", "PRESET_HALF", "encode_jpeg", "decode_jpeg",
    "KEYPOINT_COUNT", "KEYPOINT_CHANNELS", "WIRE_BYTES_F32",
    "CodecError", "pack_keypoints", "unpack_keypoints",
    "OpusEncoder", "OpusDecoder", "OPUS_ANCHOR",
]
