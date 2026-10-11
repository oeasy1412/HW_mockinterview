"""成本参数模型与加载。参数文件入库，变更走 PR + source_run_id 溯源。"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter, model_validator

from ..schema.placement import Branch
from ..util.config import ConfigError


class NodeCost(BaseModel):
    L_ms: float = Field(ge=0)
    R_ms: float = Field(ge=0, default=0.0)
    forced_local: bool = False  # ⟹ s→i 容量 INF（永不进 server 侧）
    forced_remote: bool = False  # ⟹ i→t 容量 INF（预留）
    forbidden_local: bool = False  # ⟹ i→t 容量 INF（如弱PC 跑不动某档；内核侧 C1 机制）
    forbidden_remote: bool = False  # ⟹ s→i 容量 INF（预留）
    movable: bool = False  # 无任何 flag 即可动；每支路恰一个 movable（validator 强制）


class EdgeCost(BaseModel):
    bytes: float = Field(gt=0)


class BranchParams(BaseModel):
    unit: Literal["frame", "audio_second", "sentence"]
    nodes: dict[str, NodeCost]
    edges: dict[str, EdgeCost]  # 键 "u-v"

    @model_validator(mode="after")
    def _check(self) -> "BranchParams":
        # 边端点必须存在
        for key in self.edges:
            parts = key.rsplit("-", 1)
            if len(parts) != 2 or parts[0] not in self.nodes or parts[1] not in self.nodes:
                raise ValueError(f"edge {key!r} endpoints must exist in nodes {sorted(self.nodes)}")
        # 图连通（无向 BFS）
        if self.nodes:
            adj: dict[str, list[str]] = {n: [] for n in self.nodes}
            for key in self.edges:
                u, v = key.rsplit("-", 1)
                adj[u].append(v)
                adj[v].append(u)
            seen = {next(iter(self.nodes))}
            stack = list(seen)
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            if seen != set(self.nodes):
                raise ValueError(f"branch graph not connected: unreachable {sorted(set(self.nodes) - seen)}")
        # 恰一个 movable
        movable = [n for n, c in self.nodes.items() if c.movable]
        if len(movable) != 1:
            raise ValueError(f"exactly one movable node required, got {movable}")
        return self

    @property
    def movable_node(self) -> str:
        return next(n for n, c in self.nodes.items() if c.movable)


class CostMeta(BaseModel):
    schema_ver: Literal[1] = 1
    source_run_id: str
    updated: str
    notes: str = ""


class CostParams(BaseModel):
    meta: CostMeta
    branches: dict[Branch, BranchParams]  # 三支路齐备

    @model_validator(mode="after")
    def _check(self) -> "CostParams":
        missing = sorted({"pose", "asr", "score"} - set(self.branches))
        if missing:
            raise ValueError(f"branches missing: {missing}")
        return self


def load_params(path: str | Path | None = None) -> CostParams:
    """默认 common/costmodel/params.toml（模块同级）。"""
    p = Path(path) if path is not None else Path(__file__).resolve().parent / "params.toml"
    return load_params_toml(p.read_text(encoding="utf-8"))


def load_params_toml(data: str | bytes, *, complete: bool = True) -> CostParams:
    """测试内联 TOML 直载。文件格式：[meta] + 顶层支路表（[pose]/[asr]/[score]），
    适配为 CostParams.branches 结构；ValidationError 原样抛。"""
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid params TOML: {e}") from e
    meta = CostMeta.model_validate(parsed.get("meta", {}))
    branches = {k: BranchParams.model_validate(v) for k, v in parsed.items() if k != "meta"}
    if complete:
        return CostParams(meta=meta, branches=branches)
    # 单支路小图（测试构造）：跳过"三支路齐备"整体校验，成员仍逐支路验证
    return CostParams.model_construct(meta=meta, branches=branches)
