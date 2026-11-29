"""种子参数方向性 + 参数模型校验负例。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from common.costmodel import MonitorSnapshot, load_params, load_params_toml
from common.costmodel.params import CostParams

_GOLDEN_META = 'source_run_id = "20261011T1915Z_profile_8845"'


def test_seed_loads_and_is_golden() -> None:
    params = load_params()
    assert params.meta.source_run_id == "20261011T1915Z_profile_8845"
    assert params.meta.schema_ver == 1
    assert set(params.branches) == {"pose", "asr", "score"}
    # 锚点数字抽查（20261011T1915Z_profile_8845，p50 口径）
    assert params.branches["pose"].nodes["infer"].L_ms == pytest.approx(24.46)   # pose c1 实测 p50=24.4623
    assert params.branches["asr"].nodes["decode"].L_ms == pytest.approx(36.5)   # zipformer RTF 0.0365
    assert params.branches["asr"].nodes["decode"].R_ms == pytest.approx(93.0)   # paraformer RTF 0.093
    assert params.branches["score"].nodes["forward"].L_ms == pytest.approx(228.8)  # laya 单题本机实测
    assert params.branches["pose"].edges["capture-infer"].bytes == pytest.approx(71640)
    assert params.branches["asr"].edges["capture-decode"].bytes == pytest.approx(2705)  # Opus 21638.4bps
    # 每支路恰一个 movable
    for bp in params.branches.values():
        assert sum(1 for n in bp.nodes.values() if n.movable) == 1


def test_seed_direction_gbps() -> None:
    """1Gbps：pose/asr/score → client/client/server；pose 千兆直连下本地仍略优（实测回填后 25.493 < 25.840，见基础架构.md）。"""
    from common.costmodel import solve_min_cut

    params = load_params()
    sol = solve_min_cut(MonitorSnapshot(bw_ewma_mbps=1000.0), params)
    assert sol.params_version == "20261011T1915Z_profile_8845"
    assert set(sol.branches) == {"pose", "asr", "score"}
    # pose 全本地 = capture 1.033 + infer 24.46 + render 0 = 25.493
    # pose 全远程割 = 1.033 + 71640B@1Gbps 0.57312 + 24.23 + 528B@1Gbps 0.004224 = 25.840344 → 本地胜
    assert sol.branches["pose"].side == "client"
    assert sol.branches["pose"].cut_cost_ms == pytest.approx(25.493, abs=1e-3)
    # asr 全本地 = capture 0.1787 + zipformer 36.5 = 36.6787 < 全远程 93.207（质量仲裁归外壳）
    assert sol.branches["asr"].side == "client"
    assert sol.branches["asr"].cut_cost_ms == pytest.approx(36.6787, abs=1e-3)
    assert sol.branches["score"].side == "server"
    # score 远程 = paraformer 219.4 + 200B@1Gbps 0.0016 = 219.4016 < 本地 228.8
    assert sol.branches["score"].cut_cost_ms == pytest.approx(219.4016, abs=1e-3)


def test_seed_direction_6mbps() -> None:
    """6Mbps：pose 全远程 121.487 > 全本地 25.493 → client（对齐"6Mbps→本地"）。"""
    from common.costmodel import solve_min_cut

    sol = solve_min_cut(MonitorSnapshot(bw_ewma_mbps=6.0), load_params())
    # pose 全本地 = 1.033 + 24.46 + 0 = 25.493；全远程 = 1.033 + 71640B@6Mbps 95.52 + 24.23 + 528B@6Mbps 0.704 = 121.487
    assert sol.branches["pose"].side == "client"
    assert sol.branches["pose"].cut_cost_ms == pytest.approx(25.493, abs=1e-3)
    # asr 全远程 = 0.1787 + 93 + 2705B@6Mbps 3.606667 + 0.8579B@6Mbps 0.001144 = 96.787 > 全本地 36.6787 → client
    assert sol.branches["asr"].side == "client"
    # score 全远程 = 219.4 + 200B@6Mbps 0.266667 = 219.667 < 本地 228.8 → server
    assert sol.branches["score"].side == "server"


def test_missing_branch_rejected() -> None:
    data = f"""
[meta]
schema_ver = 1
{_GOLDEN_META}
updated = "2026-10-11"
[pose]
unit = "frame"
[pose.nodes.infer]
L_ms = 1.0
movable = true
"""
    with pytest.raises(ValidationError, match="missing"):
        load_params_toml(data)


def test_edge_endpoint_must_exist() -> None:
    data = f"""
[meta]
schema_ver = 1
{_GOLDEN_META}
updated = "2026-10-11"
[pose]
unit = "frame"
[pose.nodes.a]
L_ms = 1.0
movable = true
[pose.nodes.b]
L_ms = 1.0
[pose.edges.a-ghost]
bytes = 10
"""
    with pytest.raises(ValidationError, match="endpoints"):
        load_params_toml(data)


def test_disconnected_graph_rejected() -> None:
    data = f"""
[meta]
schema_ver = 1
{_GOLDEN_META}
updated = "2026-10-11"
[pose]
unit = "frame"
[pose.nodes.a]
L_ms = 1.0
movable = true
[pose.nodes.b]
L_ms = 1.0
[pose.nodes.c]
L_ms = 1.0
[pose.edges.a-b]
bytes = 10
"""
    with pytest.raises(ValidationError, match="not connected"):
        load_params_toml(data)


def test_movable_count_must_be_one() -> None:
    data = f"""
[meta]
schema_ver = 1
{_GOLDEN_META}
updated = "2026-10-11"
[pose]
unit = "frame"
[pose.nodes.a]
L_ms = 1.0
movable = true
[pose.nodes.b]
L_ms = 1.0
movable = true
[pose.edges.a-b]
bytes = 10
"""
    with pytest.raises(ValidationError, match="movable"):
        load_params_toml(data)


def test_zero_movable_rejected() -> None:
    data = f"""
[meta]
schema_ver = 1
{_GOLDEN_META}
updated = "2026-10-11"
[pose]
unit = "frame"
[pose.nodes.a]
L_ms = 1.0
[pose.nodes.b]
L_ms = 1.0
[pose.edges.a-b]
bytes = 10
"""
    with pytest.raises(ValidationError, match="movable"):
        load_params_toml(data)


def test_negative_bytes_rejected() -> None:
    data = f"""
[meta]
schema_ver = 1
{_GOLDEN_META}
updated = "2026-10-11"
[pose]
unit = "frame"
[pose.nodes.a]
L_ms = 1.0
movable = true
[pose.nodes.b]
L_ms = 1.0
[pose.edges.a-b]
bytes = 0
"""
    with pytest.raises(ValidationError):
        load_params_toml(data)


def test_costparams_model_direct() -> None:
    assert issubclass(CostParams, object)  # 模型可导入可继承校验（烟测级）
