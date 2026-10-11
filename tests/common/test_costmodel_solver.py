"""T6 验收：手算用例 A/B/C（不依赖种子文件，内联 TOML）+ c_ij 边界。"""

from __future__ import annotations

import pytest

from common.costmodel import (
    BranchLoad,
    MonitorSnapshot,
    build_branch_graph,
    c_ij_ms,
    load_params_toml,
    solve_branch,
    solve_min_cut,
)

_POSE_TOML = """
[meta]
schema_ver = 1
source_run_id = "test-pose"
updated = "2026-10-11"
[pose]
unit = "frame"
[pose.nodes.capture]
L_ms = 5.0
forced_local = true
[pose.nodes.infer]
L_ms = 25.0
R_ms = 20.0
movable = true
[pose.nodes.render]
L_ms = 0.0
forced_local = true
[pose.edges.capture-infer]
bytes = 46694
[pose.edges.infer-render]
bytes = 528
"""

_ASR_TOML = """
[meta]
schema_ver = 1
source_run_id = "test-asr"
updated = "2026-10-11"
[asr]
unit = "audio_second"
[asr.nodes.capture]
L_ms = 2.0
forced_local = true
[asr.nodes.decode]
L_ms = 40.0
R_ms = 30.0
movable = true
[asr.nodes.caption]
L_ms = 0.0
forced_local = true
[asr.edges.capture-decode]
bytes = 3000
[asr.edges.decode-caption]
bytes = 500
"""

_ASR_FORBIDDEN_TOML = _ASR_TOML.replace(
    "movable = true", "movable = true\nforbidden_local = true", 1
)


def _snap(mbps: float) -> MonitorSnapshot:
    return MonitorSnapshot(bw_ewma_mbps=mbps)


# ---- 用例 A（姿态，同图双带宽） ----

def test_a1_100mbps_remote() -> None:
    params = load_params_toml(_POSE_TOML, complete=False)
    bp = params.branches["pose"]
    placement = solve_branch("pose", bp, 100e6)
    assert placement.side == "server"
    # 远程割 = 5 + 3.73552 + 20 + 0.04224 = 28.77776
    assert placement.cut_cost_ms == pytest.approx(28.7778, abs=1e-3)
    assert placement.nodes == {"capture": "client", "infer": "server", "render": "client"}


def test_a2_1mbps_local() -> None:
    params = load_params_toml(_POSE_TOML, complete=False)
    placement = solve_branch("pose", params.branches["pose"], 1e6)
    assert placement.side == "client"
    # 本地割 = 5 + 25 + 0 = 30（远程 402.776 被弃）
    assert placement.cut_cost_ms == pytest.approx(30.0, abs=1e-3)
    assert placement.nodes["infer"] == "client"


def test_a3_forced_local_never_migrates() -> None:
    params = load_params_toml(_POSE_TOML, complete=False)
    for bw in (100e6, 1e6, 1e9):
        placement = solve_branch("pose", params.branches["pose"], bw)
        assert placement.nodes["capture"] == "client"
        assert placement.nodes["render"] == "client"


# ---- 用例 B（语音，同图双带宽） ----

def test_b1_1gbps_remote() -> None:
    params = load_params_toml(_ASR_TOML, complete=False)
    placement = solve_branch("asr", params.branches["asr"], 1e9)
    assert placement.side == "server"
    # 远程割 = 2 + 0.024 + 30 + 0.004 = 32.028 < 全本地 42
    assert placement.cut_cost_ms == pytest.approx(32.028, abs=1e-3)


def test_b2_1mbps_local() -> None:
    params = load_params_toml(_ASR_TOML, complete=False)
    placement = solve_branch("asr", params.branches["asr"], 1e6)
    assert placement.side == "client"
    # 本地割 = 2 + 40 + 0 = 42（远程 60 被弃）
    assert placement.cut_cost_ms == pytest.approx(42.0, abs=1e-3)


# ---- 用例 C（forbidden_local INF 边 = 内核侧禁用机制） ----

def test_c_forbidden_local_forces_server() -> None:
    params = load_params_toml(_ASR_FORBIDDEN_TOML, complete=False)
    for bw in (1e9, 1e6):
        placement = solve_branch("asr", params.branches["asr"], bw)
        assert placement.side == "server"


# ---- 节点级 EWMA 覆盖 ----

def test_node_level_override_changes_cut() -> None:
    params = load_params_toml(_POSE_TOML, complete=False)
    # R_infer 抬到 1000ms：即使 100Mbps 也应回本地（30 < 5+C1+1000+C2）
    placement = solve_branch("pose", params.branches["pose"], 100e6, R_ms={"infer": 1000.0})
    assert placement.side == "client"


def test_solve_min_cut_override_precedence() -> None:
    params = load_params_toml(_ASR_TOML, complete=False)
    # snapshot 级覆盖 movable R（强PC 变慢）：远程 2+C+1000+C2 → 本地必胜
    snap_r = MonitorSnapshot(
        bw_ewma_mbps=1000.0,
        branch={"asr": BranchLoad(L_local_ms=0.0, L_remote_ms=1000.0)},
    )
    assert solve_min_cut(snap_r, params).branches["asr"].side == "client"
    # snapshot 级覆盖 movable L（弱PC 变慢）：本地 2+1000 → 远程必胜
    snap_l = MonitorSnapshot(
        bw_ewma_mbps=1000.0,
        branch={"asr": BranchLoad(L_local_ms=1000.0, L_remote_ms=0.0)},
    )
    assert solve_min_cut(snap_l, params).branches["asr"].side == "server"


# ---- c_ij_ms 边界 ----

def test_c_ij_values_and_boundary() -> None:
    from common.costmodel.solver import INF_COST

    assert c_ij_ms(46694, 1e8) == pytest.approx(3.73552, abs=1e-6)
    assert c_ij_ms(528, 1e8) == pytest.approx(0.04224, abs=1e-6)
    # D-守卫（联调实测修复）：带宽未知/为 0 → 返回 INF_COST（安全侧全本地），不再抛 ValueError
    assert c_ij_ms(100, 0) == INF_COST
    assert c_ij_ms(100, -1) == INF_COST


def test_build_branch_graph_shape() -> None:
    params = load_params_toml(_POSE_TOML, complete=False)
    g = build_branch_graph(params.branches["pose"], 100e6)
    assert set(g.nodes) == {"client", "server", "capture", "infer", "render"}
    assert g["client"]["capture"]["capacity"] == 1e9  # forced_local：s→i INF(=inf_cost 缺省 1e9)
    assert g["capture"]["server"]["capacity"] == pytest.approx(5.0)
    assert g["client"]["infer"]["capacity"] == pytest.approx(20.0)  # s→i = R_i
    assert g["infer"]["server"]["capacity"] == pytest.approx(25.0)  # i→t = L_i
    assert g["capture"]["infer"]["capacity"] == pytest.approx(3.73552, abs=1e-6)
    assert g["infer"]["capture"]["capacity"] == pytest.approx(3.73552, abs=1e-6)  # 双向


def test_total_cost_sums_branches() -> None:
    combined = _POSE_TOML + "\n[asr]" + _ASR_TOML.split("[asr]", 1)[1]
    params = load_params_toml(combined, complete=False)
    sol = solve_min_cut(_snap(1000.0), params)  # 1000 Mbps
    assert sol.bw_bps == pytest.approx(1e9)
    assert set(sol.branches) == {"pose", "asr"}
    assert sol.total_cost_ms == pytest.approx(
        sol.branches["pose"].cut_cost_ms + sol.branches["asr"].cut_cost_ms, abs=1e-9
    )


