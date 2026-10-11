"""T6 验收（用例 E）：种子参数方向性 + 参数模型校验负例。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from common.costmodel import MonitorSnapshot, load_params, load_params_toml
from common.costmodel.params import CostParams

_GOLDEN_META = 'source_run_id = "smoke-20261011-seed"'


def test_seed_loads_and_is_golden() -> None:
    params = load_params()
    assert params.meta.source_run_id == "smoke-20261011-seed"
    assert params.meta.schema_ver == 1
    assert set(params.branches) == {"pose", "asr", "score"}
    # 锚点数字抽查（smoke-20261011）
    assert params.branches["pose"].nodes["infer"].L_ms == pytest.approx(23.8)   # pose c1
    assert params.branches["asr"].nodes["decode"].L_ms == pytest.approx(40.0)   # zipformer RTF 0.040
    assert params.branches["asr"].nodes["decode"].R_ms == pytest.approx(50.0)   # paraformer
    assert params.branches["score"].nodes["forward"].L_ms == pytest.approx(167.9)  # laya 单题
    assert params.branches["pose"].edges["capture-infer"].bytes == pytest.approx(46694)
    assert params.branches["asr"].edges["capture-decode"].bytes == pytest.approx(3000)  # Opus 24kbps
    # 每支路恰一个 movable
    for bp in params.branches.values():
        assert sum(1 for n in bp.nodes.values() if n.movable) == 1


def test_seed_direction_gbps() -> None:
    """1Gbps：pose/asr/score → server/server/client；pose 割值 23.378（定稿 §5.2.4 千兆直连→远程）。"""
    from common.costmodel import solve_min_cut

    params = load_params()
    sol = solve_min_cut(MonitorSnapshot(bw_ewma_mbps=1000.0), params)
    assert sol.params_version == "smoke-20261011-seed"
    assert set(sol.branches) == {"pose", "asr", "score"}
    assert sol.branches["pose"].side == "server"
    assert sol.branches["pose"].cut_cost_ms == pytest.approx(23.378, abs=1e-3)
    assert sol.branches["asr"].side == "client"  # 内核时延解：本地 45 < 远程 55.028（质量仲裁归外壳）
    assert sol.branches["asr"].cut_cost_ms == pytest.approx(45.0, abs=1e-3)
    assert sol.branches["score"].side == "server"
    assert sol.branches["score"].cut_cost_ms == pytest.approx(150.002, abs=1e-3)


def test_seed_direction_6mbps() -> None:
    """6Mbps：pose 85.963 > 31.8 → client（对齐"6Mbps→本地"）。"""
    from common.costmodel import solve_min_cut

    sol = solve_min_cut(MonitorSnapshot(bw_ewma_mbps=6.0), load_params())
    assert sol.branches["pose"].side == "client"
    assert sol.branches["pose"].cut_cost_ms == pytest.approx(31.8, abs=1e-3)
    assert sol.branches["asr"].side == "client"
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
