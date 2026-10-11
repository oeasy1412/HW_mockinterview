"""配置真相一致化守卫（B2-04）。

- 三个 client toml 显式写的 [control.thresholds] 键必须是 Thresholds 的合法字段
  且与冻结默认相等（写错键名=静默失效，这里先红）；
- EventRules 产出的每个事件 id 都能落进 Reason 枚举（_REASON_FALLBACK 已删，
  新增规则忘扩枚举时这里红，不再静默落 EV_PERIODIC）；
- server.toml 不得再出现 [controlplane] 决策参数对照死表（唯一真相在 client [control]）；
- R_bps 表只有 common.costmodel.params 一份（monitor/rule_shell 同引一对象）；
- SignalHub 的 laya streak 判定吃注入的 Thresholds（调阈值必达 hub）。
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from client.control import rule_shell
from client.control.decider import DecisionFSM
from client.control.events import EventRules, Thresholds
from client.control.monitor import SignalHub
from common.costmodel import params as cost_params
from common.schema.placement import Assignment, PlacementConfig, Reason
from common.telemetry import make_event
from common.util.clock import MonoClock

REPO = Path(__file__).resolve().parents[2]
CLIENT_TOMLS = ("client_real.toml", "client_weak.toml", "client_loopback.toml")


@pytest.mark.parametrize("name", CLIENT_TOMLS)
def test_client_toml_threshold_keys_match_frozen_defaults(name: str) -> None:
    data = tomllib.loads((REPO / "configs" / name).read_text(encoding="utf-8"))
    explicit = data["control"]["thresholds"]
    defaults = Thresholds()
    for key, value in explicit.items():
        assert key in Thresholds.model_fields, f"{name}: 未知阈值键 {key}（拼错=静默失效）"
        assert value == getattr(defaults, key), \
            f"{name}: {key}={value} 偏离冻结默认 {getattr(defaults, key)}（D4 定稿不得擅改）"


def test_every_eventrules_id_maps_to_reason_enum() -> None:
    for eid in EventRules.PRIORITY:
        assert isinstance(DecisionFSM._reason_of(eid), Reason), f"{eid!r} 未落 Reason 枚举"
        assert DecisionFSM._reason_of(eid) is not Reason.EV_PERIODIC, \
            f"事件 id {eid!r} 落 EV_PERIODIC = 枚举未收编（静默口径失真）"
    # ":branch" 后缀取基名
    assert DecisionFSM._reason_of("EV_DEV_RECOVER:pose") is Reason.EV_DEV_RECOVER
    assert DecisionFSM._reason_of("EV_DEV_OVERLOAD:asr") is Reason.EV_DEV_OVERLOAD


def test_server_toml_has_no_controlplane_mirror_table() -> None:
    data = tomllib.loads((REPO / "configs" / "server.toml").read_text(encoding="utf-8"))
    assert "controlplane" not in data, \
        "决策参数唯一真相在 client [control]，server 侧对照死表禁止回归"


def test_r_bps_table_single_point_identity() -> None:
    # monitor 与 rule_shell 引用的都是 params 模块同一函数对象（非各自复刻）
    import client.control.monitor as monitor_mod
    assert monitor_mod.pose_r_mbps is cost_params.pose_r_mbps
    assert rule_shell.pose_r_mbps is cost_params.pose_r_mbps
    assert rule_shell.asr_r_mbps is cost_params.asr_r_mbps


def test_tier_by_band_follows_thresholds_not_hardcode() -> None:
    th = Thresholds()
    assert rule_shell.tier_by_band(th.bw_l0_up + 0.1, th) == "L0"
    assert rule_shell.tier_by_band(th.bw_l0_up - 0.1, th) == "L1"
    assert rule_shell.tier_by_band(th.bw_l2_up + 0.01, th) == "L2"
    assert rule_shell.tier_by_band(th.bw_l2_up - 0.01, th) == "L3"
    # 收紧上界 → 同一 bw 落不同档（阈值真在起作用，非残留硬编码）
    tight = Thresholds(bw_l0_up=0.6)
    assert rule_shell.tier_by_band(1.0, tight) == "L0"
    assert rule_shell.tier_by_band(1.0, th) == "L2"  # 1.0 > bw_l2_up=0.5；收紧 bw_l0_up 后同 bw → L0


def _score_client_placement() -> PlacementConfig:
    return PlacementConfig(
        epoch=1, tier=None,
        assignments={
            "pose": Assignment(side="server", tier="c2", params={"fps": 15}),
            "asr": Assignment(side="server", tier="paraformer-large-int8"),
            "score": Assignment(side="client", tier="rubric"),
        },
        reason=Reason.EV_MANUAL, origin_ts_ms=0.0)

def test_signal_hub_laya_streak_thresholds_injectable() -> None:
    """调 Thresholds.laya_max_ms 必须改变 hub streak 判定（B2-04③ 的存在意义）。"""
    ms = 400.0
    custom = Thresholds(laya_max_ms=300.0, laya_min_ms=100.0)
    hub = SignalHub(placement_provider=_score_client_placement, thresholds=custom)
    hub.on_telemetry(make_event("client", "score.infer_ms",
                                {"infer_ms": ms, "side": "client"}, "score",
                                clock=MonoClock()))
    _, over, under = hub.laya()
    assert (over, under) == (1, 0)  # 400>300 记过载（默认 500 下不会）
    hub_d = SignalHub(placement_provider=_score_client_placement)  # 缺省 = 冻结默认
    hub_d.on_telemetry(make_event("client", "score.infer_ms",
                                  {"infer_ms": ms, "side": "client"}, "score",
                                  clock=MonoClock()))
    _, over, under = hub_d.laya()
    assert (over, under) == (0, 0)  # 400 < 500 不记
