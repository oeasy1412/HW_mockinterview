"""T3 验收：合法配置 / 各约束负例 / epoch 助手 / merged_onto / l3_failback。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from common.schema import (
    Assignment,
    EPOCH_VALVE_BIT,
    EpochRegression,
    PlacementConfig,
    PlacementPatch,
    check_epoch_monotonic,
    l3_failback_placement,
    merge_epoch,
    valve_epoch,
)


def _full(**asr) -> dict:
    return {
        "pose": Assignment(side="client", tier="c1", params={"fps": 30, "preset": "640x480"}),
        "asr": Assignment(side="client", tier="zipformer-zh-14M-int8"),
        "score": Assignment(side="client", tier="rubric"),
        **asr,
    }


def _cfg(**kw) -> PlacementConfig:
    return PlacementConfig(epoch=1, reason="EV_MANUAL", origin_ts_ms=0.0, **kw)


def test_legal_l0_remote() -> None:
    cfg = _cfg(
        assignments={
            "pose": Assignment(side="server", tier="c2", params={"fps": 30, "preset": "640x480"}),
            "asr": Assignment(side="server", tier="paraformer-large-int8"),
            "score": Assignment(side="server", tier="laya-322M"),
        },
        tier="L0",
    )
    assert cfg.epoch == 1


def test_legal_l2_mixed() -> None:
    cfg = _cfg(
        assignments={
            "pose": Assignment(side="server", tier="c1", params={"fps": 15, "preset": "320x240"}),
            "asr": Assignment(side="server", tier="paraformer-large-int8"),
            "score": Assignment(side="client", tier="rubric"),
        },
        tier="L2",
    )
    assert cfg.assignments["pose"].params["fps"] == 15


def test_legal_l3_all_local() -> None:
    cfg = _cfg(assignments=_full(), tier="L3")
    assert cfg.assignments["asr"].tier == "zipformer-zh-14M-int8"


def test_missing_branch_key() -> None:
    with pytest.raises(ValidationError, match="missing branches"):
        _cfg(assignments={"pose": Assignment(side="client", tier="c0"),
                          "asr": Assignment(side="client", tier="zipformer-zh-14M-int8")})


def test_invalid_tier_for_branch() -> None:
    with pytest.raises(ValidationError, match="invalid tier"):
        _cfg(assignments=_full(pose=Assignment(side="client", tier="c9")))


def test_c1_asr_client_paraformer_rejected() -> None:
    with pytest.raises(ValidationError, match="C1"):
        _cfg(assignments=_full(asr=Assignment(side="client", tier="paraformer-large-int8")))


def test_c2_asr_server_zipformer_rejected() -> None:
    with pytest.raises(ValidationError, match="C2"):
        _cfg(assignments=_full(asr=Assignment(side="server", tier="zipformer-zh-14M-int8")))


def test_c5_rubric_on_server_rejected() -> None:
    with pytest.raises(ValidationError, match="C5"):
        _cfg(assignments=_full(score=Assignment(side="server", tier="rubric")))


def test_pose_fps_illegal_value() -> None:
    with pytest.raises(ValidationError, match="fps"):
        _cfg(assignments=_full(
            pose=Assignment(side="client", tier="c0", params={"fps": 24})))


def test_pose_fps15_with_640x480_rejected() -> None:
    with pytest.raises(ValidationError, match="preset"):
        _cfg(assignments=_full(
            pose=Assignment(side="server", tier="c1", params={"fps": 15, "preset": "640x480"})))


def test_epoch_monotonic() -> None:
    with pytest.raises(EpochRegression):
        check_epoch_monotonic(5, 5)
    with pytest.raises(EpochRegression):
        check_epoch_monotonic(5, 4)
    check_epoch_monotonic(5, 6)  # 不抛


def test_merge_epoch() -> None:
    assert merge_epoch(3, 7) == 7
    assert merge_epoch(9, 2) == 9
    # 高位命名空间：自切 L3 后从 0x8000_0001 继续
    hi = 0x8000_0000 | (5 + 1)
    assert merge_epoch(5, hi) == hi


def test_valve_epoch_formula_and_high_band_never_returns_low() -> None:
    """P0-A：高位命名空间公式唯一属主 + 一旦进高段不再回低位。"""
    assert EPOCH_VALVE_BIT == 0x8000_0000
    assert valve_epoch(0) == 0x8000_0001
    assert valve_epoch(42) == 0x8000_0000 | 43
    assert valve_epoch(0x8000_0005) == 0x8000_0006  # 高段内继续 +1
    # merge 保高：阀后低位 hello/server 已知 epoch 不得把状态拉回去
    hi = valve_epoch(5)
    assert merge_epoch(5, hi) == hi
    # 低位常规 epoch 被单调校验拒绝
    with pytest.raises(EpochRegression):
        check_epoch_monotonic(hi, 6)


def test_patch_merged_onto() -> None:
    current = _cfg(assignments=_full())
    patch = PlacementPatch(
        epoch=2,
        assignments={"pose": Assignment(side="server", tier="c2",
                                        params={"fps": 30, "preset": "640x480"})},
        reason="EV_BW_UP",
        origin_ts_ms=123.0,
    )
    merged = patch.merged_onto(current)
    assert merged.epoch == 2
    assert merged.assignments["pose"].side == "server"  # 提及支路被覆盖
    assert merged.assignments["asr"] == current.assignments["asr"]  # 未提及支路保留
    assert merged.assignments["score"] == current.assignments["score"]


def test_patch_requires_at_least_one_branch() -> None:
    with pytest.raises(ValidationError):
        PlacementPatch(epoch=2, assignments={}, reason="EV_MANUAL", origin_ts_ms=0.0)


def test_l3_failback_placement() -> None:
    p = l3_failback_placement(1, 123.0)
    assert p.assignments["pose"].side == "client"
    assert p.assignments["pose"].tier == "c1"
    assert p.assignments["pose"].params == {"fps": 30, "preset": "640x480"}
    assert p.assignments["asr"].side == "client"
    assert p.assignments["asr"].tier == "zipformer-zh-14M-int8"
    assert p.assignments["score"].side == "client"
    assert p.assignments["score"].tier == "rubric"
    assert p.reason.value == "EV_FAILBACK"  # 构造即过整体校验器
