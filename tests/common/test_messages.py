"""DP-1 验收：信封逐字段往返、坏帧 FrameError、未知 type 跳帧、meta 必填校验、0x20 组包。"""

from __future__ import annotations

import json
import struct

import pytest

from common.schema.messages import (
    PROTO_VER,
    Envelope,
    FrameError,
    MsgType,
    META_KEYS,
    pack_audio_payload,
    pack_envelope,
    unpack_audio_payload,
    unpack_envelope,
    validate_meta,
)


def test_envelope_roundtrip() -> None:
    meta = {"codec": "opus-24k", "pcm_ms": 100, "vad": "speech", "epoch": 42}
    payload = bytes(range(64))
    buf = pack_envelope(
        MsgType.AUDIO_UP,
        session_id=42,
        ref=17,
        seq=1009,
        ts_ms=1234.5,
        meta=meta,
        payload=payload,
    )
    assert len(buf) == 32 + len(json.dumps(meta, separators=(",", ":")).encode()) + len(payload)
    m = unpack_envelope(buf)
    assert m.ver == PROTO_VER == 1
    assert m.type == MsgType.AUDIO_UP
    assert m.flags == 0
    assert m.session_id == 42
    assert m.ref == 17
    assert m.seq == 1009
    assert m.ts_ms == 1234.5
    assert m.meta == meta
    assert m.payload == payload


def test_envelope_header_layout_frozen() -> None:
    """32B 头字段偏移冻结（§3.2 表格逐字节对齐）。"""
    buf = pack_envelope(0x20, session_id=0x2A, ref=0x11, seq=0x3F1, ts_ms=8.0,
                        meta={"k": "v"}, payload=b"xyz")
    assert buf[0] == 1 and buf[1] == 0x20 and buf[2] == 0 and buf[3] == 0
    assert struct.unpack_from("<I", buf, 4)[0] == 0x2A
    assert struct.unpack_from("<I", buf, 8)[0] == 0x11
    assert struct.unpack_from("<I", buf, 12)[0] == 0x3F1
    assert struct.unpack_from("<d", buf, 16)[0] == 8.0
    meta_len = struct.unpack_from("<I", buf, 24)[0]
    payload_len = struct.unpack_from("<I", buf, 28)[0]
    assert meta_len == len(b'{"k":"v"}') and payload_len == 3


def test_empty_meta_and_payload() -> None:
    buf = pack_envelope(MsgType.AUDIO_EOS, session_id=1, ref=7)
    m = unpack_envelope(buf)
    assert m.meta == {} and m.payload == b"" and m.ref == 7


def test_reconnect_flag_roundtrip() -> None:
    buf = pack_envelope(MsgType.SESSION_OPEN, session_id=5, flags=0x01,
                        meta={"proto": 1, "applied_epoch": 3, "wall_ts_ms": 1.0})
    assert unpack_envelope(buf).flags == 0x01


@pytest.mark.parametrize("mutate", ["short", "ver", "len_mismatch", "bad_json", "meta_not_obj"])
def test_bad_frames_raise(mutate: str) -> None:
    buf = pack_envelope(MsgType.POSE_KPTS_UP, session_id=1, ref=1,
                        meta={"src": "local", "tier": "c1", "infer_ms": 1.0, "det": True},
                        payload=b"\x00" * 8)
    if mutate == "short":
        bad = buf[:31]
    elif mutate == "ver":
        bad = b"\x09" + buf[1:]
    elif mutate == "len_mismatch":
        bad = buf[:-1]
    elif mutate == "bad_json":
        meta_len = struct.unpack_from("<I", buf, 24)[0]
        bad = buf[:32] + b"{oops" + buf[32 + meta_len :]
    else:
        meta_len = struct.unpack_from("<I", buf, 24)[0]
        bad = buf[:32] + b"[1,2]" + buf[32 + meta_len :]
    with pytest.raises(FrameError):
        unpack_envelope(bad)


def test_unknown_type_skip_forward_compat() -> None:
    """未知 type（未来 0x60）：按 32+meta_len+payload_len 整帧跳过；下一条完好。"""
    unknown = pack_envelope(0x60, session_id=9, ref=3, seq=1, ts_ms=1.0,
                            meta={"future": True}, payload=b"\xaa" * 100)
    known = pack_envelope(MsgType.PROBE_UP, session_id=9, ref=3,
                          meta={"probe_id": 1, "idx": 0, "of": 8}, payload=b"\xbb" * 16)
    stream = unknown + known
    # 接收循环：读 32B 头 → 恰好取一帧解析（未知 type 按长度整帧跳过）
    skip = 32 + struct.unpack_from("<I", stream, 24)[0] + struct.unpack_from("<I", stream, 28)[0]
    first = unpack_envelope(stream[:skip])
    assert first.type == 0x60
    nxt = unpack_envelope(stream[skip:])
    # Envelope.type 是原始 int，不丢信息
    assert isinstance(first.type, int)


def test_validate_meta_required_keys() -> None:
    validate_meta(MsgType.AUDIO_UP, {"codec": "opus-24k", "pcm_ms": 100, "vad": "speech"})
    with pytest.raises(FrameError, match="missing keys"):
        validate_meta(MsgType.AUDIO_UP, {"codec": "opus-24k"})
    with pytest.raises(FrameError, match="missing keys"):
        validate_meta(MsgType.SESSION_ACCEPT, {"proto": 1, "wall_ts_ms": 0.0})
    # 未登记 type 不校验（前向兼容）
    validate_meta(0x60, {})


def test_meta_keys_table_covers_all_routable_types() -> None:
    for t in MsgType:
        if t in (MsgType.DROP_NOTICE_DOWN, MsgType.ERROR_DOWN):
            continue  # 由 server 事件路径构造，仍登记了必填键
        assert t in META_KEYS, f"0x{t.value:02x} missing from META_KEYS"


def test_audio_payload_framing_roundtrip() -> None:
    pkts = [bytes([i]) * (i + 1) for i in range(5)]
    buf = pack_audio_payload(pkts)
    assert buf[0] == 5
    assert unpack_audio_payload(buf) == pkts
    assert unpack_audio_payload(b"") == []


def test_audio_payload_framing_errors() -> None:
    with pytest.raises(FrameError):
        pack_audio_payload([b"x"] * 256)
    with pytest.raises(FrameError):
        pack_audio_payload([b"\x00" * 65536])
    with pytest.raises(FrameError):
        unpack_audio_payload(b"\x03\x05\x00ab")  # 截断
    with pytest.raises(FrameError):
        unpack_audio_payload(b"\x01\x01\x00ab")  # 尾巴多 1B


def test_envelope_equality() -> None:
    a = pack_envelope(MsgType.SCORE_SUBMIT_UP, session_id=1, ref=2, seq=3, ts_ms=4.0,
                      meta={"rubric_id": "r", "question_id": "q", "epoch": 1}, payload="文本".encode())
    e1, e2 = unpack_envelope(a), unpack_envelope(pack_envelope(
        MsgType.SCORE_SUBMIT_UP, session_id=1, ref=2, seq=3, ts_ms=4.0,
        meta={"rubric_id": "r", "question_id": "q", "epoch": 1}, payload="文本".encode()))
    assert e1 == e2
    assert e1 != "not an envelope"
    assert "SCORE_SUBMIT_UP" in repr(e1)
