"""T5 验收：pack/unpack 精确往返、544B 线长、half 档、坏流负例、validate 负例。"""

from __future__ import annotations

import numpy as np
import pytest

from common.backends.types import validate_keypoints
from common.codec import WIRE_BYTES_F32, CodecError, pack_keypoints, unpack_keypoints
from common.codec.keypoints import _HEADER, KEYPOINT_COUNT


def _pts() -> np.ndarray:
    rng = np.random.default_rng(7)
    return (rng.random((33, 4)) * 0.5).astype(np.float32)


def test_exact_roundtrip() -> None:
    pts = _pts()
    ts, seq, out = unpack_keypoints(pack_keypoints(12.5, 7, pts))
    assert ts == 12.5
    assert seq == 7
    assert np.allclose(pts, out, atol=1e-6)
    assert out.dtype == np.float32 and out.shape == (33, 4)


def test_wire_length_544() -> None:
    assert WIRE_BYTES_F32 == 544
    assert len(pack_keypoints(0.0, 0, _pts())) == 544
    assert _HEADER.size == 16
    assert KEYPOINT_COUNT == 33


def test_half_mode_roundtrip() -> None:
    pts = _pts()
    buf = pack_keypoints(1.0, 2, pts, half=True)
    assert len(buf) == 16 + 264
    ts, seq, out = unpack_keypoints(buf)
    assert (ts, seq) == (1.0, 2)
    assert np.allclose(pts, out, atol=1e-3)  # f16 精度


def test_bad_magic_rejected() -> None:
    buf = pack_keypoints(0.0, 0, _pts())
    bad = b"XX" + buf[2:]
    with pytest.raises(CodecError, match="magic"):
        unpack_keypoints(bad)


def test_truncated_rejected() -> None:
    buf = pack_keypoints(0.0, 0, _pts())
    with pytest.raises(CodecError):
        unpack_keypoints(buf[:100])
    with pytest.raises(CodecError):
        unpack_keypoints(buf[:8])


def test_pack_validates_before_pack() -> None:
    with pytest.raises(ValueError):
        pack_keypoints(0.0, 0, np.zeros((3, 4), np.float32))  # shape
    with pytest.raises(ValueError):
        pack_keypoints(0.0, 0, np.zeros((33, 4), np.float64))  # dtype
    out_of_range = np.full((33, 4), 0.5, np.float32)
    out_of_range[0, 0] = 1.5  # x 越界
    with pytest.raises(ValueError):
        pack_keypoints(0.0, 0, out_of_range)


def test_validate_negative_cases() -> None:
    with pytest.raises(ValueError, match="shape"):
        validate_keypoints(np.zeros((33, 3), np.float32))
    with pytest.raises(ValueError, match="dtype"):
        validate_keypoints(np.zeros((33, 4), np.float64))
    bad_vis = np.zeros((33, 4), np.float32)
    bad_vis[:, 3] = 2.0
    with pytest.raises(ValueError, match="visibility"):
        validate_keypoints(bad_vis)
    validate_keypoints(np.zeros((33, 4), np.float32))  # 全零合法
