"""EnginePools.ensure_* 懒建语义（B2-12 验收）：ensure_asr 补齐 + 锁内单实例。

背景（02-server P1-4）：pose/asr 的 host.apply 未预热档曾裸调私有 _make_* 并无锁写
dict——冷建绕锁。B2-12 后统一走 ensure_pose/ensure_asr（拿 pools._lock）。
prefer_stub=True 全程合成桩，不加载真实模型。
"""

from __future__ import annotations

import threading

from common.schema.placement import Assignment
from server.remote_host.asr_host import AsrHost
from server.remote_host.pools import EnginePools
from server.remote_host.pose_host import PoseHost

_ASR_TIERS = ("paraformer-large-int8", "zipformer-zh-14M-int8")


def _empty_pools() -> EnginePools:
    return EnginePools(pose_tiers=(), asr_tiers=(), score_tiers=(),
                       preload_laya=False, prefer_stub=True)


def test_ensure_asr_lazy_builds_once() -> None:
    pools = _empty_pools()
    assert pools.asr == {}  # 空池：构造期零模型加载
    eng = pools.ensure_asr("zipformer-zh-14M-int8")
    assert pools.asr["zipformer-zh-14M-int8"] is eng  # 懒建入库
    assert pools.ensure_asr("zipformer-zh-14M-int8") is eng  # 二次调用同一实例
    assert pools.asr_warm_ms["zipformer-zh-14M-int8"] == 0.0


def test_ensure_asr_thread_safe_single_instance() -> None:
    """锁内懒建：4 线程并发 ensure 同一档 → 恰一个引擎实例（裸写 dict 的旧路径
    在此场景会重复冷建/竞态覆盖）。"""
    pools = _empty_pools()
    out: list = []
    barrier = threading.Barrier(4)

    def go() -> None:
        barrier.wait()
        out.append(pools.ensure_asr("paraformer-large-int8"))

    ts = [threading.Thread(target=go) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(out) == 4
    assert len({id(e) for e in out}) == 1  # 单实例


def test_asr_apply_cold_tier_routes_through_ensure() -> None:
    """host.apply 到未预热档：引擎经 ensure_asr 入池（拿锁），指针切换完成。"""
    pools = _empty_pools()
    pools.asr["paraformer-large-int8"] = pools._make_asr("paraformer-large-int8")
    host = AsrHost(pools, send=lambda *a, **k: None)
    try:
        assert "zipformer-zh-14M-int8" not in pools.asr
        host.apply(Assignment(side="server", tier="zipformer-zh-14M-int8"))
        assert "zipformer-zh-14M-int8" in pools.asr  # 冷建走 ensure_asr
        assert host.tier == "zipformer-zh-14M-int8"
        assert host._engine is pools.asr["zipformer-zh-14M-int8"]
    finally:
        host.stop()


def test_pose_apply_cold_tier_routes_through_ensure() -> None:
    pools = _empty_pools()
    pools.pose["c2"] = pools._make_pose("c2")
    host = PoseHost(pools, send=lambda *a, **k: None)
    try:
        assert "c0" not in pools.pose
        host.apply(Assignment(side="server", tier="c0"))
        assert "c0" in pools.pose  # 冷建走 ensure_pose（拿锁）
        assert host.tier == "c0"
        assert host._engine is pools.pose["c0"]
    finally:
        host.stop()
