"""rule_shell — 规则外壳（T9，定稿 ADR-C5：外壳不算图、内核不写规则）。

C1-C6 复断言 + 上行预算 + 仲裁；入参 cand 来自 _materialize（min-cut 解的物化）。
asr 质量覆盖（定稿）：asr.side=client 仅当 asr 过载限制位置位、或标称档 L3/failback
——其余场景一律回 server（zipformer L≈40ms < paraformer R≈50ms+C，内核恒判 client，
本壳覆盖之）。预算降阶序 = 视频→评分→语音（pose: c2→c1→本地c1→本地c0；
asr: paraformer→zipformer(本地)；score: laya→rubric(本地)）。
"""

from __future__ import annotations

from typing import Any

from common.costmodel.params import asr_r_mbps, pose_r_mbps
from common.costmodel.solver import MonitorSnapshot
from common.schema.placement import (
    ASR_CLIENT_TIER, ASR_SERVER_TIER, Assignment, PlacementConfig,
    SCORE_CLIENT_TIER, SCORE_SERVER_TIER,
)
from .events import Thresholds

# side→tier 档位目录单点 = common.schema.placement（锁定元组派生，上方 import 转出口）；
# 防漂移守卫见 tests/common/test_tier_catalog.py。
C4_BW_CEILING_MBPS = 12.0   # §4.4 C4：server pose 30fps 仅在 BW>12 时保留
BUDGET_SHARE = 0.8          # Σ R_bps(remote) ≤ bw×0.8

# pose 降阶序列（R_bps Mbps）：c2@server 5.5 → c1@server 2.1 → c1@client 0.127 → c0@client 0


def tier_by_band(bw_mbps: float, th: Thresholds) -> str:
    """>bw_l0_up→L0；>bw_l1_up→L1；>bw_l2_up→L2；否则 L3（D4 定案边界；
    迟滞界唯一来源 = Thresholds，B2-04 删默认参数第三份硬编码）。"""
    if bw_mbps > th.bw_l0_up:
        return "L0"
    if bw_mbps > th.bw_l1_up:
        return "L1"
    if bw_mbps > th.bw_l2_up:
        return "L2"
    return "L3"


def _pose_assignment(tier_key: str) -> Assignment:
    """tier_key ∈ {L0,L1,L2,L3} → §2.3 档位映射（preset 与 schema C3 对齐：15fps⟹320）。"""
    if tier_key == "L0":
        return Assignment(side="server", tier="c2",
                          params={"fps": 15, "preset": "320x240"})
    if tier_key == "L1":
        return Assignment(side="server", tier="c1",
                          params={"fps": 15, "preset": "320x240"})
    if tier_key == "L2":
        return Assignment(side="client", tier="c1", params={"fps": 30})
    return Assignment(side="client", tier="c0", params={"fps": 30, "preset": "640x480"})


def tier_assignments(tier_key: str) -> dict[str, Assignment]:
    """全局档 → 三支路 assignments（FORCE_TIER 与 L3 failback 共用）。"""
    return {
        "pose": _pose_assignment(tier_key),
        "asr": Assignment(side="client" if tier_key == "L3" else "server",
                          tier=ASR_CLIENT_TIER if tier_key == "L3" else ASR_SERVER_TIER),
        "score": Assignment(side="client" if tier_key == "L3" else "server",
                            tier=SCORE_CLIENT_TIER if tier_key == "L3" else SCORE_SERVER_TIER),
    }


def _branch_r(a: Assignment, branch: str) -> float:
    """单支路上行速率（Mbps）——R_bps 表单点 = common.costmodel.params（B2-04）。"""
    if branch == "pose":
        return pose_r_mbps(a.side, a.tier)
    if branch == "asr":
        return asr_r_mbps(a.side)
    return 0.0


def _demote_pose(a: Assignment) -> Assignment | None:
    if a.side == "server" and a.tier == "c2":
        return a.model_copy(update={"tier": "c1", "params": {"fps": 15}})
    if a.side == "server" and a.tier == "c1":
        return Assignment(side="client", tier="c1", params={"fps": 30})
    if a.side == "client" and a.tier == "c1":
        return a.model_copy(update={"tier": "c0"})
    return None  # c0 本地=底


def _demote_asr(a: Assignment) -> Assignment | None:
    if a.side == "server":
        return Assignment(side="client", tier=ASR_CLIENT_TIER)
    return None


def _demote_score(a: Assignment) -> Assignment | None:
    if a.side == "server":
        return Assignment(side="client", tier=SCORE_CLIENT_TIER)
    return None
_DEMOTE = {"pose": _demote_pose, "asr": _demote_asr, "score": _demote_score}


def _enforce_c_rules(asg: dict[str, Assignment], snap: MonitorSnapshot,
                     restrictions: dict[str, str | None]) -> list[str]:
    """C1-C6 原位修正；返回修正过的规则名列表。"""
    fixed: list[str] = []
    asr = asg["asr"]
    if asr.side == "client" and asr.tier != ASR_CLIENT_TIER:  # C1
        asg["asr"] = asr.model_copy(update={"tier": ASR_CLIENT_TIER})
        fixed.append("C1")
    if asr.side == "server" and asr.tier != ASR_SERVER_TIER:  # C2
        asg["asr"] = asr.model_copy(update={"tier": ASR_SERVER_TIER})
        fixed.append("C2")
    pose = asg["pose"]
    params = dict(pose.params)
    if params.get("fps") == 15 and params.get("preset") != "320x240":  # C3（含缺省补齐）
        params["preset"] = "320x240"
        asg["pose"] = pose.model_copy(update={"params": params})
        fixed.append("C3")
    bw = snap.bw_ewma_mbps
    if (pose.side == "server" and params.get("fps") == 30
            and bw <= C4_BW_CEILING_MBPS):  # C4
        params["fps"] = 15
        params["preset"] = "320x240"
        asg["pose"] = pose.model_copy(update={"params": params})
        fixed.append("C4")
    score = asg["score"]
    if score.tier == SCORE_CLIENT_TIER and score.side != "client":  # C5
        asg["score"] = score.model_copy(update={"side": "client"})
        fixed.append("C5")
    # C6：配置不得触碰 9300/9301/8000（schema 无端口字段，恒过；保留断言位防 schema 演进）
    for b, a in asg.items():
        for k in a.params:
            if "port" in k.lower():
                raise AssertionError(f"C6: params key {k!r} would touch ports")
    return fixed


def _remote_r_total(asg: dict[str, Assignment]) -> float:
    return sum(_branch_r(a, b) for b, a in asg.items() if a.side == "server")


def _arbitrate_asr(asg: dict[str, Assignment], restrictions: dict[str, str | None],
                   nominal_tier: str | None) -> bool:
    """asr 质量覆盖：非（限制位/L3）场景一律回 server。返回是否做了改写。"""
    asr = asg["asr"]
    if asr.side == "client" and restrictions.get("asr") != "overload" \
            and nominal_tier != "L3":
        asg["asr"] = Assignment(side="server", tier=ASR_SERVER_TIER)
        return True
    return False


def apply(cand: PlacementConfig, snap: MonitorSnapshot,
          restrictions: dict[str, str | None]) -> PlacementConfig:
    """C1-C6 复断言 + 上行预算 + 仲裁（对 schema 再断言一次，双保险）。"""
    asg: dict[str, Assignment] = {b: a.model_copy() for b, a in cand.assignments.items()}
    nominal = cand.tier
    _enforce_c_rules(asg, snap, restrictions)
    _arbitrate_asr(asg, restrictions, nominal)
    # 预算：Σ R_bps(remote) ≤ bw×0.8；超限按 视频→评分→语音 逐阶降
    budget = snap.bw_ewma_mbps * BUDGET_SHARE
    guard = 0
    while _remote_r_total(asg) > budget and guard < 16:
        guard += 1
        demoted = False
        for b in ("pose", "score", "asr"):  # 视频→评分→语音
            a = asg[b]
            if a.side != "server":
                continue
            nxt = _DEMOTE[b](a)
            if nxt is not None:
                asg[b] = nxt
                demoted = True
                break
        if not demoted:
            break  # 全部到底仍超 → 交由 validate_only 报 BUDGET（保守放行现状）
    return cand.model_copy(update={
        "assignments": asg,
        "tier": nominal or tier_by_band(snap.bw_ewma_mbps),
    })


def validate_only(cfg: PlacementConfig, snap: MonitorSnapshot,
                  restrictions: dict[str, str | None]) -> str | None:
    """违反返回 "C1".."C6"/"BUDGET"/"ARBIT"，否则 None（executor 复检入口）。"""
    asg = {b: a.model_copy() for b, a in cfg.assignments.items()}
    asr = asg["asr"]
    if asr.side == "client" and asr.tier != ASR_CLIENT_TIER:
        return "C1"
    if asr.side == "server" and asr.tier != ASR_SERVER_TIER:
        return "C2"
    pose = asg["pose"]
    if pose.params.get("fps") == 15 and pose.params.get("preset") not in (None, "320x240"):
        return "C3"
    if (pose.side == "server" and pose.params.get("fps") == 30
            and snap.bw_ewma_mbps <= C4_BW_CEILING_MBPS):
        return "C4"
    if asg["score"].tier == SCORE_CLIENT_TIER and asg["score"].side != "client":
        return "C5"
    if _arbitration_violated(asg, restrictions, cfg.tier):
        return "ARBIT"
    if _remote_r_total(asg) > snap.bw_ewma_mbps * BUDGET_SHARE + 1e-9:
        return "BUDGET"
    return None


def _arbitration_violated(asg: dict[str, Assignment],
                          restrictions: dict[str, str | None],
                          nominal: str | None) -> bool:
    asr = asg["asr"]
    return (asr.side == "client" and restrictions.get("asr") != "overload"
            and nominal != "L3")
