"""placement schema — 支路/档位/epoch 助手。接口消费者：03 控制面（决策器/执行器）。"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Union

from pydantic import BaseModel, Field, model_validator

# 锁定支路键（定稿示例的 "scorer" 不用）
Branch = Literal["pose", "asr", "score"]
Side = Literal["client", "server"]
GlobalTier = Literal["L0", "L1", "L2", "L3"]


class Reason(str, Enum):
    """事件 ID 枚举（控制台日志流直接显示）。"""

    EV_BW_DOWN = "EV_BW_DOWN"  # 带宽降，持续窗成立
    EV_BW_UP = "EV_BW_UP"  # 带宽恢复（跳档）
    EV_RTT_UP = "EV_RTT_UP"  # RTT 飙升（姿态延迟触发）
    EV_DEV_OVERLOAD = "EV_DEV_OVERLOAD"  # 弱PC 效果信号过载（fps/RTF/laya 耗时）
    EV_SVR_OVERLOAD = "EV_SVR_OVERLOAD"  # 强PC R_i 劣化/网关排队
    EV_SVR_DEAD = "EV_SVR_DEAD"  # 心跳 3s 无响应（安全阀）
    EV_PERIODIC = "EV_PERIODIC"  # 5s 周期兜底重解
    EV_MANUAL = "EV_MANUAL"  # 控制台手动 SET_PLACEMENT
    EV_FORCE = "EV_FORCE"  # FORCE_TIER 生效产生的 placement
    EV_FAILBACK = "EV_FAILBACK"  # 执行器自切 L3
    EV_BACKLOG = "EV_BACKLOG"  # 数据面发送积压（抢占信号；B2-04 枚举收编表外 id）
    EV_RTT_DOWN = "EV_RTT_DOWN"  # RTT 恢复（EventRules 恢复沿）
    EV_DEV_RECOVER = "EV_DEV_RECOVER"  # 弱PC 效果信号恢复（patch reason 取基名，branch 走遥测）


POSE_TIER = ("c0", "c1", "c2")
ASR_TIER = ("paraformer-large-int8", "zipformer-zh-14M-int8")  # 锁定档位串
SCORE_TIER = ("laya-322M", "rubric")
# side→tier 唯一合法组合（C1/C2/C5 校验器、l3_failback 与 client rule_shell 的共同
# 引用点）。序位由上方锁定元组决定，消费方一律引名，勿再手写字面量。
ASR_CLIENT_TIER = ASR_TIER[1]
ASR_SERVER_TIER = ASR_TIER[0]
SCORE_CLIENT_TIER = SCORE_TIER[1]
SCORE_SERVER_TIER = SCORE_TIER[0]

_BRANCH_TIERS: dict[str, tuple[str, ...]] = {
    "pose": POSE_TIER,
    "asr": ASR_TIER,
    "score": SCORE_TIER,
}

_POSE_FPS_LEGAL = {30, 15, 10}


class Assignment(BaseModel):
    """单支路放置：side + tier + 透传参数。tier 合法值按支路校验（PlacementConfig._check）。"""

    side: Side
    tier: str
    params: dict[str, Union[float, int, str]] = {}
    # pose.params 约定键：fps∈{30,15,10}、preset∈{"640x480","320x240"}；其余键执行器忽略


class PlacementConfig(BaseModel):
    """全量放置配置（执行器持有的当前状态）。执行永远以 assignments 为准。"""

    schema_ver: Literal[1] = 1
    epoch: int = Field(ge=0)  # 全局单调；执行器入口 check_epoch_monotonic
    tier: GlobalTier | None = None  # 全局标称档（演示叙事）；执行永远以 assignments 为准
    assignments: dict[Branch, Assignment]  # 三支路键必须齐备
    reason: Reason
    origin_ts_ms: float  # 决策时刻（MonoClock）；ACK.applied_ms = 执行时刻 - origin_ts_ms

    @model_validator(mode="after")
    def _check(self) -> "PlacementConfig":
        # ① assignments 三键齐备
        missing = sorted(set(_BRANCH_TIERS) - set(self.assignments))
        if missing:
            raise ValueError(f"assignments missing branches: {missing}")
        for branch, asg in self.assignments.items():
            # ② tier∈对应支路枚举
            if asg.tier not in _BRANCH_TIERS[branch]:
                raise ValueError(
                    f"invalid tier {asg.tier!r} for branch {branch!r}; "
                    f"legal: {_BRANCH_TIERS[branch]}"
                )
        asr = self.assignments["asr"]
        # ③ C1: asr.side=client ⟹ tier=ASR_CLIENT_TIER（弱PC paraformer RTF 临界，禁用组合）
        if asr.side == "client" and asr.tier != ASR_CLIENT_TIER:
            raise ValueError(f"C1: asr on client requires tier='{ASR_CLIENT_TIER}'")
        # ④ C2: asr.side=server ⟹ tier=ASR_SERVER_TIER
        if asr.side == "server" and asr.tier != ASR_SERVER_TIER:
            raise ValueError(f"C2: asr on server requires tier='{ASR_SERVER_TIER}'")
        score = self.assignments["score"]
        # ⑤ C5: score.tier=SCORE_CLIENT_TIER ⟹ score.side=client（L3 兜底恒全本地）
        if score.tier == SCORE_CLIENT_TIER and score.side != "client":
            raise ValueError(f"C5: score tier='{SCORE_CLIENT_TIER}' requires side='client'")
        pose = self.assignments["pose"]
        fps = pose.params.get("fps")
        if "fps" in pose.params:
            # ⑥ fps∈{30,15,10}
            if fps not in _POSE_FPS_LEGAL:
                raise ValueError(f"pose.params fps must be in {sorted(_POSE_FPS_LEGAL)}, got {fps!r}")
            preset = pose.params.get("preset")
            # ⑥ fps=15 且 preset 存在 ⟹ preset="320x240"（C3 正向由执行器联动）
            if fps == 15 and preset is not None and preset != "320x240":
                raise ValueError(f"pose.params fps=15 requires preset='320x240', got {preset!r}")
        return self


class PlacementPatch(BaseModel):
    """SET_PLACEMENT 线上载荷：最小 patch，只携带变化支路（支路独立滑动的协议基础）。"""

    schema_ver: Literal[1] = 1
    epoch: int = Field(ge=0)
    assignments: dict[Branch, Assignment]  # 子集允许（≥1 键）
    reason: Reason
    origin_ts_ms: float

    @model_validator(mode="after")
    def _check(self) -> "PlacementPatch":
        if not self.assignments:
            raise ValueError("patch must carry at least one branch assignment")
        return self

    def merged_onto(self, current: PlacementConfig) -> PlacementConfig:
        """current.assignments 浅拷贝后按键覆盖 → PlacementConfig（合并后整体过校验器）。"""
        merged = dict(current.assignments)
        merged.update(self.assignments)
        return PlacementConfig(
            schema_ver=current.schema_ver,
            epoch=self.epoch,
            tier=current.tier,
            assignments=merged,
            reason=self.reason,
            origin_ts_ms=self.origin_ts_ms,
        )


class EpochRegression(ValueError):
    """epoch 乱序回滚（防旧 placement 覆盖新状态）。"""


def check_epoch_monotonic(current: int, incoming: int) -> None:
    """incoming <= current → EpochRegression（防乱序回滚；幂等重发同 epoch 由执行器按
    '无变化 ACK' 处理，不走本函数的放行路径）。"""
    if incoming <= current:
        raise EpochRegression(f"incoming epoch {incoming} <= current {current}")


def merge_epoch(a: int, b: int) -> int:
    """max(a, b)。执行器自切 L3 的 epoch'=valve_epoch(epoch)（高位命名空间，01/02/03
    三计划约定，PlanControl/PlanDataPlane 共用）；重连后双方以此对齐并从 max
    继续单调递增。后果：一旦进入过高段，常规 epoch 也必须位于高段继续递增，
    禁止再发低位 epoch（会被单调校验拒绝）。"""
    return max(a, b)


EPOCH_VALVE_BIT = 0x8000_0000  # 安全阀高位命名空间（D6 公式唯一属主）


def valve_epoch(current: int) -> int:
    """安全阀自切 L3 的唯一 epoch 公式：0x8000_0000|(current+1)。

    执行器/router 各自持有 epoch 时禁止再各自手算（02-client P0-1：双源曾致 FSM 脱
    同步）；高位命名空间一旦进入，merge_epoch 取 max 保证不回低位。"""
    return EPOCH_VALVE_BIT | (current + 1)


def l3_failback_placement(
    epoch: int, origin_ts_ms: float, pose_tier: str = "c1"
) -> PlacementConfig:
    """安全阀全本地形态：pose={client, pose_tier(默认 c1), {fps:30,preset:"640x480"}}、
    asr={client, zipformer-zh-14M-int8}、score={client, rubric}、reason=EV_FAILBACK。
    执行器心跳超时直接调用，不手拼 dict。"""
    return PlacementConfig(
        epoch=epoch,
        tier="L3",
        assignments={
            "pose": Assignment(
                side="client", tier=pose_tier, params={"fps": 30, "preset": "640x480"}
            ),
            "asr": Assignment(side="client", tier=ASR_CLIENT_TIER),
            "score": Assignment(side="client", tier=SCORE_CLIENT_TIER),
        },
        reason=Reason.EV_FAILBACK,
        origin_ts_ms=origin_ts_ms,
    )
