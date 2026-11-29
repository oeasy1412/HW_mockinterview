"""telemetry schema — kind 常量表 + 线模型。SDK（common/telemetry/）从此 import。"""

from __future__ import annotations

import re
from typing import Any, Union

from pydantic import BaseModel, Field

from .placement import Branch, Side

TELEMETRY_KINDS: tuple[str, ...] = (
    "net.rtt_ms", "net.bw_probe", "ws.backlog_bytes",
    "pose.fps", "pose.infer_ms", "asr.rtf", "score.infer_ms",
    "host.cpu_pct", "host.mem_pct", "host.net_bps", "host.battery_pct",
    "placement.changed",
)  # kind 常量表；SDK 从此 import，不重复定义

_KIND_RE = re.compile(
    "^(?:" + "|".join(map(re.escape, TELEMETRY_KINDS)) + "|fault\\.[a-z0-9_]+)$"
)  # 由 TELEMETRY_KINDS 单点生成（加 kind 只改 tuple）；fault.* 前缀开放（降级梯子/异常计数）



class TelemetryEvent(BaseModel):
    """遥测线模型：每端独立单调 seq，供汇聚侧查空洞/乱序。"""

    schema_ver: int = Field(default=1, ge=1, le=1)
    seq: int = Field(ge=0)  # 每端独立单调序列，供汇聚侧查空洞/乱序
    ts_ms: float  # MonoClock 单调毫秒
    wall_ts_ms: float  # 墙钟伴随（落盘对齐实验时钟）
    side: Side
    branch: Branch | None = None  # host.*/placement.* 可为 None
    kind: str = Field(pattern=_KIND_RE)
    value: Union[float, dict[str, Any]]
    session_id: str | None = None  # 全程不变（ID 连续性口径）

    @classmethod
    def is_valid_kind(cls, kind: str) -> bool:
        return bool(_KIND_RE.match(kind))
