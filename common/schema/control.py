"""control schema — 9300 控制面五消息判别联合 + parse/dump。
冻结声明：文档模型、非生产线格式（真相在 commands.py/control_ws/control_link+decider；漂移未消解，parse_control 不接线）。
"""

from __future__ import annotations

from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, Field, TypeAdapter

from .placement import Assignment, Branch, GlobalTier, Reason


class SetPlacementMsg(BaseModel):
    cmd: Literal["SET_PLACEMENT"]
    epoch: int
    patch: dict[Branch, Assignment]  # 最小 patch
    reason: Reason
    origin_ts_ms: float


class AckMsg(BaseModel):
    cmd: Literal["ACK"]
    epoch: int
    ok: bool
    applied_ms: float | None = None  # = 执行完成时刻 - origin_ts_ms；切分时延直接观测
    error: str | None = None
    detail: dict[Branch, str] = {}  # 如 {"asr": "resubscribed", "pose": "crossfaded"}


class ForceTierMsg(BaseModel):
    cmd: Literal["FORCE_TIER"]
    tier: GlobalTier
    ttl_s: float = 30.0  # 到期回落自主决策；旁路迟滞/冷却由决策器实现
    release: bool = False  # R5：true=解除 FORCE（清钉住立即回自动）；tier 仅作 schema 兼容占位


class InjectWeakNetMsg(BaseModel):
    cmd: Literal["INJECT_WEAK_NET"]
    rate_mbps: float = Field(gt=0)
    latency_ms: float = Field(ge=0, default=0)
    loss_pct: float = Field(ge=0, le=100, default=0)
    jitter_ms: float = Field(ge=0, default=0)
    target: Literal["media"] = "media"  # 铁律：只允许数据面 9000，schema 层硬编码拒绝他值
    ttl_s: float = 20.0


class HeartbeatMsg(BaseModel):
    cmd: Literal["HEARTBEAT"]
    ts_ms: float  # 发送方 MonoClock.now_ms()


ControlMessage: TypeAlias = Annotated[
    SetPlacementMsg | AckMsg | ForceTierMsg | InjectWeakNetMsg | HeartbeatMsg,
    Field(discriminator="cmd"),
]

_CONTROL_ADAPTER = TypeAdapter(ControlMessage)


def parse_control(
    raw: str | bytes,
) -> SetPlacementMsg | AckMsg | ForceTierMsg | InjectWeakNetMsg | HeartbeatMsg:
    """JSON → 具体消息；非法 cmd → ValidationError。"""
    return _CONTROL_ADAPTER.validate_json(raw)


def dump_control(
    msg: SetPlacementMsg | AckMsg | ForceTierMsg | InjectWeakNetMsg | HeartbeatMsg,
) -> str:
    """model_dump_json（enum 输出 value 字符串）。"""
    return _CONTROL_ADAPTER.dump_json(msg).decode("utf-8")
