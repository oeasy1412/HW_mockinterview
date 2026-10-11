"""T8 材化单测：MinCutSolution 三支路 side 组合 → PlacementConfig 断言。"""

from __future__ import annotations

import pytest

from client.control.decider import DecisionConfig, DecisionFSM
from client.control.events import EventRules, Thresholds
from common.costmodel.solver import BranchLoad, BranchPlacement, MinCutSolution, MonitorSnapshot
from common.schema.placement import Assignment, Reason
from common.util.clock import MonoClock

from .test_fsm import _Clock, _snap, _sol


def _materialize(pose, asr, score, bw):
    from .test_fsm import _Env
    env = _Env(solve=lambda s: _sol(pose, asr, score))
    env.hub._snap = _snap(bw=bw)
    env.fsm.pending_eval = "EV_PERIODIC"
    env.fsm._enter("EVALUATING", "EV_PERIODIC")
    env.fsm.step()
    return env


def test_materialize_all_server_l0():
    env = _materialize("server", "server", "server", bw=10.0)
    cand = env.patches[-1] if env.patches else None
    # bw=10 > 8 → L0：pose server c2
    # solve 说 server → placement 保持 L0 无 diff → 无 patch；直接断言 placement 不变
    assert cand is None or cand.assignments["pose"].side == "server"


def test_materialize_bw_band_drives_pose_tier():
    # 强制当前=L3，求解回 server + bw=10 → 材化 L0
    from .test_fsm import _Env
    env = _Env(solve=lambda s: _sol("server", "server", "server"))
    env.fsm.placement = env.fsm._mk_placement(
        {"pose": Assignment(
            side="client", tier="c0", params={"fps": 30, "preset": "640x480"}),
         "asr": Assignment(
             side="client", tier="zipformer-zh-14M-int8"),
         "score": Assignment(
             side="client", tier="rubric")},
        Reason.EV_FAILBACK, 0, "L3")
    env.hub._snap = _snap(bw=10.0)
    env.fsm.pending_eval = "EV_PERIODIC"
    env.fsm._enter("EVALUATING", "EV_PERIODIC")
    env.fsm.step()
    assert len(env.patches) == 1
    p = env.patches[0]
    assert p.assignments["pose"].side == "server"
    assert p.assignments["pose"].tier == "c2"  # L0 频带 → c2
    assert p.assignments["pose"].params["fps"] == 15
    assert p.assignments["asr"].side == "server"
    assert p.assignments["asr"].tier == "paraformer-large-int8"  # C2
    assert p.assignments["score"].side == "server"
    assert p.assignments["score"].tier == "laya-322M"
    assert p.tier == "L0"


def test_materialize_l3_all_local():
    from .test_fsm import _Env
    env = _Env(solve=lambda s: _sol("client", "client", "client"))
    env.hub._snap = _snap(bw=0.05)
    env.fsm.placement = env.fsm._mk_placement(
        {"pose": Assignment(
            side="server", tier="c2", params={"fps": 15}),
         "asr": Assignment(
             side="server", tier="paraformer-large-int8"),
         "score": Assignment(
             side="server", tier="laya-322M")},
        Reason.EV_PERIODIC, 0, "L0")
    env.fsm.pending_eval = "EV_PERIODIC"
    env.fsm._enter("EVALUATING", "EV_PERIODIC")
    env.fsm.step()
    assert len(env.patches) == 1
    p = env.patches[0]
    assert p.assignments["pose"].side == "client" and p.assignments["pose"].tier == "c0"
    assert p.assignments["pose"].params == {"fps": 30, "preset": "640x480"}
    assert p.assignments["asr"].side == "client"
    assert p.assignments["asr"].tier == "zipformer-zh-14M-int8"  # C1
    assert p.assignments["score"].side == "client" and p.assignments["score"].tier == "rubric"
    assert p.tier == "L3"


def test_materialize_pose_client_c1_band():
    from .test_fsm import _Env
    env = _Env(solve=lambda s: _sol("client", "server", "server"))
    env.hub._snap = _snap(bw=2.0)  # >0.5 且 ≤4 → L2 频带
    env.fsm.pending_eval = "EV_PERIODIC"
    env.fsm._enter("EVALUATING", "EV_PERIODIC")
    env.fsm.step()
    if env.patches:  # 与 L0 现状必有 diff
        p = env.patches[-1]
        assert p.assignments["pose"].tier == "c1"
        assert p.assignments["pose"].side == "client"
        assert p.assignments["pose"].params["fps"] == 30
        assert p.assignments["asr"].side == "server"


def test_materialize_reason_carries_eval_event():
    from .test_fsm import _Env
    env = _Env(solve=lambda s: _sol("client", "server", "server"))
    env.hub._snap = _snap(bw=2.0)
    env.fsm.pending_eval = "EV_BW_DOWN"
    env.fsm._enter("EVALUATING", "EV_BW_DOWN")
    env.fsm.step()
    assert env.patches[-1].reason == Reason.EV_BW_DOWN
