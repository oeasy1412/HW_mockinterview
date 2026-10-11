"""T9 单测：C1-C6 各违规修正、预算逐阶降、asr 仲裁覆盖、tier_by_band 边界、validate_only。"""

from __future__ import annotations

import pytest

from client.control.rule_shell import (
    apply, tier_assignments, tier_by_band, validate_only,
)
from common.costmodel.solver import BranchLoad, MonitorSnapshot
from common.schema.placement import Assignment, PlacementConfig, Reason
from client.control.events import Thresholds


def _snap(bw: float = 10.0, backlog: int = 0) -> MonitorSnapshot:
    return MonitorSnapshot(
        rtt_ewma_ms=50.0, bw_ewma_mbps=bw, backlog_bytes=backlog,
        branch={
            "pose": BranchLoad(L_local_ms=15.0, L_remote_ms=8.0, R_bps=5.5e6),
            "asr": BranchLoad(L_local_ms=40.0, L_remote_ms=50.0, R_bps=0.024e6),
            "score": BranchLoad(L_local_ms=120.0, L_remote_ms=90.0, R_bps=0.0),
        },
    )


def _cfg(pose: Assignment, asr: Assignment, score: Assignment, tier="L2",
         epoch=1, strict=True) -> PlacementConfig:
    kw = dict(epoch=epoch, tier=tier,
              assignments={"pose": pose, "asr": asr, "score": score},
              reason=Reason.EV_BW_DOWN, origin_ts_ms=0.0)
    if strict:
        return PlacementConfig(**kw)
    return PlacementConfig.model_construct(**kw)  # 绕过 schema 校验（C1/C2/C5 违规样本）
_NO_REST = {"pose": None, "asr": None, "score": None}


def test_c1_asr_client_requires_zipformer() -> None:
    # 限制位置位（asr 合法驻 client）但 tier 错 → C1 修正为 zipformer
    rest = {"pose": None, "asr": "overload", "score": None}
    cand = _cfg(Assignment(side="client", tier="c1", params={"fps": 30}),
                Assignment(side="client", tier="paraformer-large-int8"),
                Assignment(side="server", tier="laya-322M"), strict=False)
    out = apply(cand, _snap(), rest)
    assert out.assignments["asr"].tier == "zipformer-zh-14M-int8"
    assert out.assignments["asr"].side == "client"  # 限制位保住 client
    assert validate_only(out, _snap(), rest) is None
    assert validate_only(cand, _snap(), rest) == "C1"
    # 无限制位 → 仲裁回 server（paraformer）
    out2 = apply(cand, _snap(), _NO_REST)
    assert out2.assignments["asr"].side == "server"
    assert out2.assignments["asr"].tier == "paraformer-large-int8"


def test_c2_asr_server_requires_paraformer() -> None:
    cand = _cfg(Assignment(side="server", tier="c1", params={"fps": 15}),
                Assignment(side="server", tier="zipformer-zh-14M-int8"),
                Assignment(side="server", tier="laya-322M"), strict=False)
    assert validate_only(cand, _snap(), _NO_REST) == "C2"
    out = apply(cand, _snap(), _NO_REST)
    assert out.assignments["asr"].tier == "paraformer-large-int8"


def test_c3_fps15_implies_preset_320() -> None:
    # 构造 15fps+640 会过不了 schema —— 直接给 15fps 无 preset，再验 apply 补 320x240
    cand = _cfg(Assignment(side="server", tier="c1", params={"fps": 15}),
                Assignment(side="server", tier="paraformer-large-int8"),
                Assignment(side="server", tier="laya-322M"))
    out = apply(cand, _snap(), _NO_REST)
    assert out.assignments["pose"].params["preset"] == "320x240"


def test_c4_server_pose_30fps_low_bw_demotes_fps() -> None:
    cand = _cfg(Assignment(side="server", tier="c2", params={"fps": 30}),
                Assignment(side="server", tier="paraformer-large-int8"),
                Assignment(side="server", tier="laya-322M"))
    snap = _snap(bw=10.0)  # ≤12 → 降 fps
    out = apply(cand, snap, _NO_REST)
    assert out.assignments["pose"].params["fps"] == 15
    assert out.assignments["pose"].params["preset"] == "320x240"
    assert validate_only(cand, snap, _NO_REST) == "C4"
    # BW=15 > 12 → 30fps 保留
    ok = apply(cand, _snap(bw=15.0), _NO_REST)
    assert ok.assignments["pose"].params["fps"] == 30


def test_c5_rubric_requires_client() -> None:
    cand = _cfg(Assignment(side="server", tier="c1", params={"fps": 15}),
                Assignment(side="server", tier="paraformer-large-int8"),
                Assignment(side="server", tier="rubric"), strict=False)
    assert validate_only(cand, _snap(), _NO_REST) == "C5"
    out = apply(cand, _snap(), _NO_REST)
    assert out.assignments["score"].side == "client"
    assert out.assignments["score"].tier == "rubric"


def test_budget_demotes_pose_ladder() -> None:
    # bw=2 → 预算 1.6Mbps；pose server c2 (5.5) 超限 → 降 c1 (2.1) 仍超 → 切本地 client c1 (0.127)
    cand = _cfg(Assignment(side="server", tier="c2", params={"fps": 15}),
                Assignment(side="server", tier="paraformer-large-int8"),
                Assignment(side="server", tier="laya-322M"))
    snap = _snap(bw=2.0)
    out = apply(cand, snap, _NO_REST)
    assert out.assignments["pose"].side == "client"
    assert out.assignments["pose"].tier == "c1"  # 关键点上行 0.127 ≤ 1.6
    assert out.assignments["asr"].side == "server"  # 0.024 → 总 0.151 达标，asr 不动


def test_budget_cascades_to_score_then_asr() -> None:
    # bw=0.2 → 预算 0.16：pose→本地(0.127) 后 asr 0.024 合计 0.151 ≤ 0.16 达标
    cand = _cfg(Assignment(side="server", tier="c2", params={"fps": 15}),
                Assignment(side="server", tier="paraformer-large-int8"),
                Assignment(side="server", tier="laya-322M"))
    out = apply(cand, _snap(bw=0.2), _NO_REST)
    assert out.assignments["pose"].side == "client"
    assert out.assignments["asr"].side == "server"
    # bw=0.05 → 预算 0.04：pose 本地、asr 也要本地（评分 R=0 不参与）
    out2 = apply(cand, _snap(bw=0.05), _NO_REST)
    assert out2.assignments["pose"].side == "client"
    assert out2.assignments["asr"].side == "client"
    assert out2.assignments["asr"].tier == "zipformer-zh-14M-int8"


def test_asr_arbitration_quality_override() -> None:
    # solve 判 client + 无限制位 + 非 L3 → 回 server
    cand = _cfg(Assignment(side="client", tier="c1", params={"fps": 30}),
                Assignment(side="client", tier="zipformer-zh-14M-int8"),
                Assignment(side="server", tier="laya-322M"))
    out = apply(cand, _snap(), _NO_REST)
    assert out.assignments["asr"].side == "server"
    assert out.assignments["asr"].tier == "paraformer-large-int8"
    assert validate_only(cand, _snap(), _NO_REST) == "ARBIT"
    # 限制位置位 → 允许 client+zipformer
    rest = {"pose": None, "asr": "overload", "score": None}
    out2 = apply(cand, _snap(), rest)
    assert out2.assignments["asr"].side == "client"
    assert validate_only(out2, _snap(), rest) is None
    # L3 → 允许全本地
    cand_l3 = _cfg(Assignment(side="client", tier="c0", params={"fps": 30, "preset": "640x480"}),
                   Assignment(side="client", tier="zipformer-zh-14M-int8"),
                   Assignment(side="client", tier="rubric"), tier="L3")
    assert validate_only(cand_l3, _snap(), _NO_REST) is None


def test_budget_cascades_to_score_then_asr() -> None:
    # bw=0.2 → 预算 0.16：pose→本地(0.127) 后 asr 0.024 合计 0.151 ≤ 0.16 达标
    cand = _cfg(Assignment(side="server", tier="c2", params={"fps": 15}),
                Assignment(side="server", tier="paraformer-large-int8"),
                Assignment(side="server", tier="laya-322M"))
    out = apply(cand, _snap(bw=0.2), _NO_REST)
    assert out.assignments["pose"].side == "client"
    assert out.assignments["asr"].side == "server"
    # bw=0.02 → 预算 0.016 < asr 0.024 → asr 也要本地（评分 R=0 不参与）
    out2 = apply(cand, _snap(bw=0.02), _NO_REST)
    assert out2.assignments["pose"].side == "client"
    assert out2.assignments["asr"].side == "client"
    assert out2.assignments["asr"].tier == "zipformer-zh-14M-int8"


@pytest.mark.parametrize("bw,expect", [(8.1, "L0"), (8.0, "L1"), (4.1, "L1"),
                                       (4.0, "L2"), (0.51, "L2"), (0.5, "L3"), (0.1, "L3")])
def test_tier_by_band_boundaries(bw: float, expect: str) -> None:
    assert tier_by_band(bw, Thresholds()) == expect


def test_tier_assignments_l3_all_local() -> None:
    asg = tier_assignments("L3")
    assert asg["pose"].side == "client" and asg["pose"].tier == "c0"
    assert asg["asr"].side == "client" and asg["asr"].tier == "zipformer-zh-14M-int8"
    assert asg["score"].side == "client" and asg["score"].tier == "rubric"
    asg0 = tier_assignments("L0")
    assert asg0["pose"].side == "server" and asg0["pose"].tier == "c2"
    assert asg0["asr"].side == "server" and asg0["score"].side == "server"
    # 可直接构造 PlacementConfig（schema 校验过）
    PlacementConfig(epoch=1, tier="L3", assignments=asg,
                    reason=Reason.EV_FORCE, origin_ts_ms=0.0)

def test_validate_only_legal_returns_none() -> None:
    cand = _cfg(Assignment(side="server", tier="c1", params={"fps": 15, "preset": "320x240"}),
                Assignment(side="server", tier="paraformer-large-int8"),
                Assignment(side="server", tier="laya-322M"), tier="L1")
    # L1 总上行 2.124 Mbps → 预算口径需 bw ≥ 2.124/0.8 ≈ 2.66
    assert validate_only(cand, _snap(bw=3.0), _NO_REST) is None
    assert validate_only(cand, _snap(bw=2.1), _NO_REST) == "BUDGET"  # 预算紧 → 交 apply 降阶
