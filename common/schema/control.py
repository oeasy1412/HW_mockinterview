"""control schema — 9300 控制面信封：五消息判别联合 + parse/dump。

冻结声明（B2-15，02-xcut F7 方案 b）：本模块是**冻结的文档模型，非生产线格式**。
生产 :9300 线格式为 ad-hoc dict，真相在三处（改线格式以它们为准，勿以本模型为准）：
1. `server/controlplane/commands.py:42-66`（console_command：包络 {"cmd","req_id",
   "payload"} 与平铺形双兼容 + 命令中继）；
2. `control_ws._on_client_msg`（client→server 下行接收分支）；
3. `control_link._rx_loop` + `decider.on_command`（client 侧接收与执行）。
已知漂移（本模型与生产不一致处，接线 parse_control 前必须先消解）：
- SetPlacementMsg.origin_ts_ms 本模型必填，生产缺省 0.0（control_ws 不校验）；
- 生产另有 hello/state/placement 等事件帧，不在五消息联合内。
parse_control 生产接线（方案 a）被上述漂移阻塞，明确不做（08 附录 G）。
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


class InjectWeakNetMsg(BaseModel):
    cmd: Literal["INJECT_WEAK_NET"]
    rate_mbps: float = Field(gt=0)
    latency_ms: float = Field(ge=0, default=0)
    loss_pct: float = Field(ge=0, le=100, default=0)
    jitter_ms: float = Field(ge=0, default=0)
    target: Literal["media"] = "media"  # 铁律：只允许数据面 9000（ADR-C3），schema 层硬编码拒绝他值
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
