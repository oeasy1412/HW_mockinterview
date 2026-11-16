"""common.schema — 线模型单点定义，client/server 两端口径一致：placement / control / telemetry 全部公开名。"""

from .control import (
    AckMsg,
    ControlMessage,
    ForceTierMsg,
    HeartbeatMsg,
    InjectWeakNetMsg,
    SetPlacementMsg,
    dump_control,
    parse_control,
)
from .placement import (
    ASR_TIER,
    POSE_TIER,
    SCORE_TIER,
    Assignment,
    Branch,
    EPOCH_VALVE_BIT,
    EpochRegression,
    GlobalTier,
    PlacementConfig,
    PlacementPatch,
    Reason,
    Side,
    check_epoch_monotonic,
    l3_failback_placement,
    merge_epoch,
    valve_epoch,
)
from .telemetry import TELEMETRY_KINDS, TelemetryEvent

__all__ = [
    # placement
    "Branch", "Side", "GlobalTier", "Reason",
    "POSE_TIER", "ASR_TIER", "SCORE_TIER",
    "Assignment", "PlacementConfig", "PlacementPatch",
    "EpochRegression", "check_epoch_monotonic", "merge_epoch", "l3_failback_placement",
    "EPOCH_VALVE_BIT", "valve_epoch",
    # control
    "SetPlacementMsg", "AckMsg", "ForceTierMsg", "InjectWeakNetMsg", "HeartbeatMsg",
    "ControlMessage", "parse_control", "dump_control",
    # telemetry
    "TelemetryEvent", "TELEMETRY_KINDS",
]
