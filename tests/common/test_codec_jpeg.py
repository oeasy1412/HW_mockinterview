"""T5 验收：jpeg 往返/单调性/负例/预设；信息性耗时打印（不硬断言，内容相关）。"""

from __future__ import annotations

import time

import numpy as np
import pytest

from common.codec import PRESET_FULL, PRESET_HALF, decode_jpeg, encode_jpeg
from common.codec.jpeg import JpegPreset


def _frame(w: int, h: int) -> np.ndarray:
    frame = np.zeros((h, w, 3), np.uint8)
    frame[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 255
    return frame


def test_roundtrip_shape_dtype() -> None:
    frame = _frame(640, 480)
    data = encode_jpeg(frame, 70)
    out = decode_jpeg(data)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.array_equal(out, decode_jpeg(data))  # 解码确定性


def test_pixel_level_roundtrip_high_quality() -> None:
    frame = _frame(320, 240)
    out = decode_jpeg(encode_jpeg(frame, 100))
    assert np.abs(out.astype(int) - frame.astype(int)).mean() < 1.0  # q100 近无损


def test_quality_monotonic_size() -> None:
    frame = _frame(640, 480)
    assert len(encode_jpeg(frame, 30)) < len(encode_jpeg(frame, 90))


def test_non_3channel_rejected() -> None:
    gray = np.zeros((48, 48), np.uint8)
    with pytest.raises(ValueError, match="BGR"):
        encode_jpeg(gray)
    with pytest.raises(ValueError, match="BGR"):
        encode_jpeg(np.zeros((48, 48, 4), np.uint8))


def test_preset_half_smaller_than_full() -> None:
    half = encode_jpeg(_frame(PRESET_HALF.width, PRESET_HALF.height), PRESET_HALF.quality)
    full = encode_jpeg(_frame(PRESET_FULL.width, PRESET_FULL.height), PRESET_FULL.quality)
    assert len(half) < len(full)
    assert PRESET_FULL == JpegPreset(640, 480, 70)
    assert PRESET_HALF == JpegPreset(320, 240, 70)


def test_single_frame_latency_informative() -> None:
    """信息性打印：640×480 q70 单帧耗时与字节数，供 profiling 对照 45.6KB 锚点。"""
    frame = _frame(640, 480)
    t0 = time.perf_counter()
    data = encode_jpeg(frame, 70)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"jpeg 640x480 q70: {len(data)}B in {dt_ms:.2f}ms (anchor 45.6KB)")
    assert 0 < len(data) < 200_000
