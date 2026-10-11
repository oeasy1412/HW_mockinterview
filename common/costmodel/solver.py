"""min-cut 建图与求解（ADR-C5 内核：纯延迟最优，不懂业务；迟滞/质量仲裁归 03 rule_shell）。"""

from __future__ import annotations

from typing import Mapping

import networkx as nx
from pydantic import BaseModel, Field

from ..schema.placement import Branch, Side
from .params import BranchParams, CostParams

S, T = "client", "server"  # 源=客户端锚点，汇=服务器锚点

INF_COST = 1e9  # 未知/零带宽 → 跨端边代价视为无穷（安全侧：一切留本地，ADR-C5 外壳语义）


def c_ij_ms(n_bytes: float, bw_bps: float) -> float:
    """C_ij = 8×bytes / BW × 1000（ms，串行传输时延/单元）。

    bw_bps<=0（探测不可用/回环失真）→ 返回 INF_COST：带宽未知时禁止任何跨端分配，
    min-cut 自然收敛到全本地（L3 安全形态），而不是让决策循环崩溃（联调实测修复）。
    """
    if bw_bps <= 0:
        return INF_COST
    return 8.0 * n_bytes / bw_bps * 1000.0


class BranchLoad(BaseModel):
    L_local_ms: float  # 该支路 movable 节点在弱PC 的推理时延 EWMA
    L_remote_ms: float  # 强PC 侧 EWMA（遥测上报）
    R_bps: float = 0.0  # 支路数据率（供外壳上行占用检查；内核不消费）


class MonitorSnapshot(BaseModel):
    """决策器监测输入（03 计划喂入；字段已与 PlanControl 对齐）。"""

    rtt_ewma_ms: float = 0.0
    bw_ewma_mbps: float  # 数据面主动探测 EWMA
    backlog_bytes: int = 0
    branch: dict[Branch, BranchLoad] = {}  # 缺省支路回落 params 内置 L/R


class BranchPlacement(BaseModel):
    branch: Branch
    side: Side  # movable 节点归属（= 该支路 side）
    nodes: dict[str, Side]  # 全节点归属（"client"/"server"）
    cut_cost_ms: float  # min-cut 值 = 该支路放置总成本（含 forced 节点 L）


class MinCutSolution(BaseModel):
    bw_bps: float
    params_version: str  # meta.source_run_id，随 placement.changed 遥测可溯
    branches: dict[Branch, BranchPlacement]
    total_cost_ms: float


def build_branch_graph(
    bp: BranchParams,
    bw_bps: float,
    *,
    L_ms: Mapping[str, float] | None = None,  # 节点级 EWMA 覆盖（缺省用 params 值）
    R_ms: Mapping[str, float] | None = None,
    inf_cost: float = INF_COST,
) -> nx.DiGraph:
    """定稿 §5.2.3 伪码直译：每节点 s→i 容量（forced_local|forbidden_remote→INF，否则 R_i）
    与 i→t 容量（forced_remote|forbidden_local→INF，否则 L_i）；数据边双向各连一条容量 C_ij。
    割掉 s→i 即 i 落 server 侧（付 R_i）；割掉 i→t 即 i 落 client 侧（付 L_i）。"""
    L = dict(L_ms) if L_ms else {}
    R = dict(R_ms) if R_ms else {}
    g = nx.DiGraph()
    g.add_node(S)
    g.add_node(T)
    for name, node in bp.nodes.items():
        g.add_node(name)
        cap_s_i = inf_cost if (node.forced_local or node.forbidden_remote) else R.get(name, node.R_ms)
        cap_i_t = inf_cost if (node.forced_remote or node.forbidden_local) else L.get(name, node.L_ms)
        g.add_edge(S, name, capacity=float(cap_s_i))
        g.add_edge(name, T, capacity=float(cap_i_t))
    for key, edge in bp.edges.items():
        u, v = key.rsplit("-", 1)
        c = c_ij_ms(edge.bytes, bw_bps)
        g.add_edge(u, v, capacity=c)
        g.add_edge(v, u, capacity=c)
    return g


def solve_branch(
    branch: Branch,
    bp: BranchParams,
    bw_bps: float,
    *,
    L_ms: Mapping[str, float] | None = None,
    R_ms: Mapping[str, float] | None = None,
) -> BranchPlacement:
    """nx.minimum_cut → 划分集 S⊆client 侧；node side = 'client' if node in S-set else 'server'。"""
    g = build_branch_graph(bp, bw_bps, L_ms=L_ms, R_ms=R_ms)
    cut_value, (reachable, _other) = nx.minimum_cut(g, S, T, capacity="capacity")
    side_of: dict[str, Side] = {n: ("client" if n in reachable else "server") for n in bp.nodes}
    return BranchPlacement(
        branch=branch,
        side=side_of[bp.movable_node],
        nodes=side_of,
        cut_cost_ms=float(cut_value),
    )


def _resolve_overrides(
    bp: BranchParams,
    node_L: Mapping[str, float] | None,
    node_R: Mapping[str, float] | None,
    load: BranchLoad | None,
) -> tuple[dict[str, float], dict[str, float]]:
    """L/R 覆盖两级优先级：节点级覆盖 > snapshot.branch[b].L_*（>0 才采纳）> params 值。"""
    L = dict(node_L) if node_L else {}
    R = dict(node_R) if node_R else {}
    if load is not None:
        movable = bp.movable_node
        if load.L_local_ms > 0 and movable not in L:
            L[movable] = load.L_local_ms
        if load.L_remote_ms > 0 and movable not in R:
            R[movable] = load.L_remote_ms
    return L, R


def solve_min_cut(
    snapshot: MonitorSnapshot,
    params: CostParams,
    *,
    L_ms: Mapping[Branch, Mapping[str, float]] | None = None,
    R_ms: Mapping[Branch, Mapping[str, float]] | None = None,
) -> MinCutSolution:
    """决策器内核入口：bw=snapshot.bw_ewma_mbps×1e6；逐支路 solve_branch；汇总 total_cost_ms。"""
    bw_bps = snapshot.bw_ewma_mbps * 1e6
    branches: dict[Branch, BranchPlacement] = {}
    total = 0.0
    for name, bp in params.branches.items():
        node_L = L_ms.get(name) if L_ms else None
        node_R = R_ms.get(name) if R_ms else None
        ov_L, ov_R = _resolve_overrides(bp, node_L, node_R, snapshot.branch.get(name))
        placement = solve_branch(name, bp, bw_bps, L_ms=ov_L or None, R_ms=ov_R or None)
        branches[name] = placement
        total += placement.cut_cost_ms
    return MinCutSolution(
        bw_bps=bw_bps,
        params_version=params.meta.source_run_id,
        branches=branches,
        total_cost_ms=total,
    )
