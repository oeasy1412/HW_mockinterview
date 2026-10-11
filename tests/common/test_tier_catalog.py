"""档位目录单点守卫（B2-02）：档位串唯一属主 = common/schema/placement.py。

- rule_shell 的 side→tier 常量是 schema 锁定元组的派生出口，⊆ 枚举即无漂移；
- asr_engine 的合法档位集直接引用 schema 元组（同一对象，非第二份目录）；
- schema C1/C2/C5 校验器与 l3_failback 只按常量判——任何人手写字面量漂移，这里先红。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from client.control import rule_shell
from common.engines import asr_engine
from common.schema import placement
from common.schema.placement import (
    ASR_CLIENT_TIER,
    ASR_SERVER_TIER,
    Assignment,
    PlacementConfig,
    Reason,
    SCORE_CLIENT_TIER,
    SCORE_SERVER_TIER,
    l3_failback_placement,
)


def _cfg(asr: Assignment | None = None, score: Assignment | None = None) -> PlacementConfig:
    """全 server 合法基线，可按支路覆写制造违规组合。"""
    return PlacementConfig(
        epoch=1,
        tier="L0",
        reason=Reason.EV_PERIODIC,
        origin_ts_ms=0.0,
        assignments={
            "pose": Assignment(side="server", tier="c2", params={"fps": 15}),
            "asr": asr or Assignment(side="server", tier=ASR_SERVER_TIER),
            "score": score or Assignment(side="server", tier=SCORE_SERVER_TIER),
        },
    )


def test_rule_shell_tiers_subset_of_schema_enums() -> None:
    assert rule_shell.ASR_CLIENT_TIER == ASR_CLIENT_TIER in placement.ASR_TIER
    assert rule_shell.ASR_SERVER_TIER == ASR_SERVER_TIER in placement.ASR_TIER
    assert rule_shell.SCORE_CLIENT_TIER == SCORE_CLIENT_TIER in placement.SCORE_TIER
    assert rule_shell.SCORE_SERVER_TIER == SCORE_SERVER_TIER in placement.SCORE_TIER


def test_engine_catalog_is_schema_tuple() -> None:
    # asr_engine 不再自持目录：合法档位集 = schema ASR_TIER（同一元组对象）
    assert asr_engine.ASR_TIER is placement.ASR_TIER


def test_engine_factory_rejects_off_catalog_tier() -> None:
    # 未知档位在触碰模型文件前即拒绝，错误文本由 ASR_TIER 驱动
    with pytest.raises(ValueError, match="ASR_TIER|expected one of"):
        asr_engine.SherpaRecognizer.create("not-a-tier", ".")


def test_c1_client_asr_forbids_server_tier() -> None:
    with pytest.raises(ValidationError, match="C1"):
        _cfg(asr=Assignment(side="client", tier=ASR_SERVER_TIER))


def test_c2_server_asr_forbids_client_tier() -> None:
    with pytest.raises(ValidationError, match="C2"):
        _cfg(asr=Assignment(side="server", tier=ASR_CLIENT_TIER))


def test_c5_server_score_forbids_client_tier() -> None:
    with pytest.raises(ValidationError, match="C5"):
        _cfg(score=Assignment(side="server", tier=SCORE_CLIENT_TIER))


def test_l3_failback_uses_client_tier_constants() -> None:
    cfg = l3_failback_placement(epoch=7, origin_ts_ms=1.0)
    assert cfg.assignments["asr"].tier == ASR_CLIENT_TIER
    assert cfg.assignments["score"].tier == SCORE_CLIENT_TIER
    # 由常量构造即通过 schema 全量校验（含 C1/C2/C5）
    cfg.model_validate(cfg.model_dump())
