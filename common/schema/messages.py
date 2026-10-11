""":9000 数据面 WS 协议 v1（冻结格式，02 计划 §3）。

32B 定长头 + meta JSON + payload；每条 WS message 恰好一条信封帧。
本模块无 IO：只含 MsgType、pack/unpack_envelope、meta TypedDict 与 META_KEYS 校验表、
0x20 音频组包（u8 包数 + N×(u16LE 长度 + packet)，见 §4）。
"""

from __future__ import annotations

import json
import struct
from enum import IntEnum
from typing import Any, ClassVar, TypedDict

PROTO_VER = 1
FLAG_RECONNECT = 0x01  # bit0，仅 SESSION_OPEN 用

# ver u8 | type u8 | flags u8 | reserved u8 | session u32 | ref u32 | seq u32 | ts f64 | meta_len u32 | payload_len u32
_HEADER = struct.Struct("<4BIIIdII")
assert _HEADER.size == 32

# 0x20 组包：u8 包数 + N×(u16LE 长度 + packet)
_AUDIO_COUNT = struct.Struct("<B")
_AUDIO_LEN = struct.Struct("<H")


class FrameError(ValueError):
    """信封线格式错误（长度/ver/JSON/组包格式）。"""


class MsgType(IntEnum):
    SESSION_OPEN = 0x00
    SESSION_ACCEPT = 0x01
    POSE_FRAME_UP = 0x10
    POSE_KPTS_UP = 0x11
    POSE_KPTS_DOWN = 0x12
    POSE_SYNC = 0x13
    AUDIO_UP = 0x20
    AUDIO_EOS = 0x21
    ASR_READY_DOWN = 0x22
    ASR_PARTIAL_DOWN = 0x23
    ASR_FINAL_DOWN = 0x24
    SCORE_SUBMIT_UP = 0x30
    SCORE_RESULT_DOWN = 0x31
    SCORE_RECORD_UP = 0x32
    DROP_NOTICE_DOWN = 0x40
    ERROR_DOWN = 0x41
    PROBE_UP = 0x50
    PROBE_ECHO = 0x51


# ---------------------------------------------------------------------------
# meta TypedDict（§3.4；★=必填进 META_KEYS，○=选填仅文档）


class SessionOpenMeta(TypedDict):
    proto: int  # ★ =1
    applied_epoch: int  # ★ client 当前生效 epoch
    wall_ts_ms: float  # ★ time.time()*1000（墙钟对齐）


class SessionAcceptMeta(TypedDict):
    proto: int  # ★
    wall_ts_ms: float  # ★
    warm: dict[str, bool]  # ★ {"pose":b,"asr":b,"score":b}


class PoseFrameMeta(TypedDict):
    w: int
    h: int
    q: int
    fps_target: int


class PoseKptsUpMeta(TypedDict):
    src: str  # ="local"
    tier: str
    infer_ms: float
    det: bool


class PoseKptsDownMeta(PoseKptsUpMeta):
    queue_ms: float  # host 队列等待（freshest-wins 观测）


class PoseSyncMeta(TypedDict):
    epoch: int
    alpha: float
    to: str  # "client"|"server"


class AudioUpMeta(TypedDict, total=False):
    codec: str  # ★ "opus-24k"|"pcm-256k"
    pcm_ms: int  # ★ =100
    vad: str  # ★ speech|silence|tail|close
    epoch: int  # ○ client 生效 epoch（错序告警用）


class AudioEosMeta(TypedDict):
    flush_ms: int  # =200 收尾静音


class AsrReadyMeta(TypedDict):
    engine: str
    warmup_ms: float


class AsrPartialMeta(TypedDict, total=False):
    engine: str  # ★
    infer_ms: float  # ○


class AsrFinalMeta(TypedDict):
    engine: str
    infer_ms: float
    rtf_ms: float  # 本句累计解码耗时/音频时长


class ScoreSubmitMeta(TypedDict):
    rubric_id: str
    question_id: str
    epoch: int


class ScoreResultMeta(TypedDict):
    engine: str
    choice: list[str]
    score: dict[str, float]
    off_topic: bool
    confidence: float
    infer_ms: float


class ScoreRecordMeta(ScoreResultMeta):
    side: str  # ="client"（本地评分镜像上行，实验留痕）


class DropNoticeMeta(TypedDict):
    of_type: int
    from_seq: int
    to_seq: int
    reason: str  # backlog|stale


class ErrorMeta(TypedDict):
    code: str  # bad_session|bad_frame|overloaded|protocol
    detail: str


class ProbeMeta(TypedDict):
    probe_id: int
    idx: int  # [0,8)
    of: int  # =8


#: 每类消息必填 meta 键（★）；发送侧构造后自检，接收侧不硬校验（前向兼容）
META_KEYS: dict[int, tuple[str, ...]] = {
    MsgType.SESSION_OPEN: ("proto", "applied_epoch", "wall_ts_ms"),
    MsgType.SESSION_ACCEPT: ("proto", "wall_ts_ms", "warm"),
    MsgType.POSE_FRAME_UP: ("w", "h", "q", "fps_target"),
    MsgType.POSE_KPTS_UP: ("src", "tier", "infer_ms", "det"),
    MsgType.POSE_KPTS_DOWN: ("src", "tier", "infer_ms", "queue_ms", "det"),
    MsgType.POSE_SYNC: ("epoch", "alpha", "to"),
    MsgType.AUDIO_UP: ("codec", "pcm_ms", "vad"),
    MsgType.AUDIO_EOS: ("flush_ms",),
    MsgType.ASR_READY_DOWN: ("engine", "warmup_ms"),
    MsgType.ASR_PARTIAL_DOWN: ("engine",),
    MsgType.ASR_FINAL_DOWN: ("engine", "infer_ms", "rtf_ms"),
    MsgType.SCORE_SUBMIT_UP: ("rubric_id", "question_id", "epoch"),
    MsgType.SCORE_RESULT_DOWN: ("engine", "choice", "score", "off_topic", "confidence", "infer_ms"),
    MsgType.SCORE_RECORD_UP: ("engine", "choice", "score", "off_topic", "confidence", "infer_ms", "side"),
    MsgType.DROP_NOTICE_DOWN: ("of_type", "from_seq", "to_seq", "reason"),
    MsgType.ERROR_DOWN: ("code", "detail"),
    MsgType.PROBE_UP: ("probe_id", "idx", "of"),
    MsgType.PROBE_ECHO: ("probe_id", "idx", "of"),
}


def validate_meta(mtype: int, meta: dict[str, Any]) -> None:
    """发送前自检：必填键缺失 → FrameError（fail-fast，防止线上半截 meta）。"""
    required = META_KEYS.get(int(mtype))
    if not required:
        return
    missing = [k for k in required if k not in meta]
    if missing:
        raise FrameError(f"meta for type 0x{int(mtype):02x} missing keys: {missing}")


class Envelope:
    """解包后的信封。type 保留原始 int（未知 type 前向兼容跳帧）。"""

    __slots__ = ("ver", "type", "flags", "session_id", "ref", "seq", "ts_ms", "meta", "payload")

    def __init__(
        self,
        type: int,
        session_id: int,
        ref: int,
        seq: int,
        ts_ms: float,
        meta: dict[str, Any],
        payload: bytes,
        *,
        ver: int = PROTO_VER,
        flags: int = 0,
    ) -> None:
        self.ver = ver
        self.type = type
        self.flags = flags
        self.session_id = session_id
        self.ref = ref
        self.seq = seq
        self.ts_ms = ts_ms
        self.meta = meta
        self.payload = payload

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        name = MsgType(self.type).name if self.type in MsgType._value2member_map_ else f"0x{self.type:02x}"
        return (
            f"Envelope({name} sid={self.session_id} ref={self.ref} seq={self.seq} "
            f"meta={self.meta} payload={len(self.payload)}B)"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Envelope):
            return NotImplemented
        return (
            self.ver == other.ver
            and self.type == other.type
            and self.flags == other.flags
            and self.session_id == other.session_id
            and self.ref == other.ref
            and self.seq == other.seq
            and self.ts_ms == other.ts_ms
            and self.meta == other.meta
            and self.payload == other.payload
        )


def pack_envelope(
    mtype: int,
    *,
    session_id: int,
    ref: int = 0,
    seq: int = 0,
    ts_ms: float = 0.0,
    meta: dict[str, Any] | None = None,
    payload: bytes = b"",
    flags: int = 0,
    ver: int = PROTO_VER,
) -> bytes:
    """信封序列化。meta 用紧凑 JSON（separators=(',',':')，UTF-8）。

    seq/ts_ms 由调用方（link/server 发送路径）填：seq=连接内单调 +1，ts_ms=MonoClock.now_ms()。
    """
    meta_buf = json.dumps(meta or {}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return _HEADER.pack(
        ver,
        int(mtype) & 0xFF,
        flags & 0xFF,
        0,
        session_id & 0xFFFFFFFF,
        ref & 0xFFFFFFFF,
        seq & 0xFFFFFFFF,
        float(ts_ms),
        len(meta_buf),
        len(payload),
    ) + meta_buf + payload


def unpack_envelope(buf: bytes | bytearray | memoryview) -> Envelope:
    """反序列化；长度/ver/JSON 不合法 → FrameError。

    完整性断言 len(buf)==32+meta_len+payload_len（计划 §3.2：不等即 ERROR+计数，由调用方消费）。
    """
    view = bytes(buf)
    if len(view) < _HEADER.size:
        raise FrameError(f"frame too short: {len(view)} < {_HEADER.size}")
    ver, mtype, flags, _res, sid, ref, seq, ts_ms, meta_len, payload_len = _HEADER.unpack_from(view)
    if ver != PROTO_VER:
        raise FrameError(f"unsupported protocol ver {ver}")
    if len(view) != _HEADER.size + meta_len + payload_len:
        raise FrameError(
            f"frame length mismatch: got {len(view)}, header says {32 + meta_len + payload_len}"
        )
    try:
        meta = json.loads(view[_HEADER.size : _HEADER.size + meta_len].decode("utf-8")) if meta_len else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FrameError(f"meta json invalid: {e}") from e
    if not isinstance(meta, dict):
        raise FrameError("meta must be a JSON object")
    payload = view[_HEADER.size + meta_len :]
    return Envelope(mtype, sid, ref, seq, ts_ms, meta, payload, ver=ver, flags=flags)


# ---------------------------------------------------------------------------
# 0x20 AUDIO_UP payload 组包（§4）：5×20ms 包 MUST 合并发送


def pack_audio_payload(packets: list[bytes]) -> bytes:
    """u8 包数 + N×(u16LE 长度 + packet)。包数>255 或单包>65535B → FrameError。"""
    if len(packets) > 0xFF:
        raise FrameError(f"too many opus packets in one block: {len(packets)} > 255")
    parts = [_AUDIO_COUNT.pack(len(packets))]
    for p in packets:
        if len(p) > 0xFFFF:
            raise FrameError(f"opus packet too large: {len(p)} > 65535")
        parts.append(_AUDIO_LEN.pack(len(p)))
        parts.append(p)
    return b"".join(parts)


def unpack_audio_payload(buf: bytes) -> list[bytes]:
    """→ opus 包序列；包数/长度越界 → FrameError。"""
    if not buf:
        return []
    n = buf[0]
    out: list[bytes] = []
    off = 1
    for _ in range(n):
        if off + 2 > len(buf):
            raise FrameError("audio payload truncated at packet length")
        (plen,) = _AUDIO_LEN.unpack_from(buf, off)
        off += 2
        if off + plen > len(buf):
            raise FrameError("audio payload truncated at packet body")
        out.append(buf[off : off + plen])
        off += plen
    if off != len(buf):
        raise FrameError(f"audio payload trailing bytes: {len(buf) - off}")
    return out
