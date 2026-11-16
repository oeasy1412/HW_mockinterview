"""执行器单测：epoch 守卫/C1 复检/ACK 钟差、安全阀 3s 直切 L3（fail_l3 路径）、注入 ttl。"""

from __future__ import annotations

import asyncio

import pytest

from client.control.executor import ExecutorConfig, PlacementExecutor, SafetyValve

from common.util.clock import MonoClock


class _Clock:
    def __init__(self) -> None:
        self.ms = 0.0

    def now_ms(self) -> float:
        return self.ms

    def wall_ms(self) -> float:
        return 1.7e12 + self.ms


class _Ack:
    def __init__(self, ok=True, applied_ms=None, detail=None):
        self.ok = ok
        self.applied_ms = applied_ms or {}
        self.detail = detail or {}


class FakeRouter:
    """记录调用的假 BranchRouter 桩：补 placement 属性与 fail_l3 的 origin_ts_ms 形参（executor 消费 router 真相）。"""

    def __init__(self, initial=None, fail_l3_ok=True):
        self.calls: list = []
        self.fail_calls = 0
        self.fail_l3_ok = fail_l3_ok
        self.placement = initial
        self._epoch = initial.epoch if initial is not None else 0
        self._applied = {"pose": 120.0, "asr": 80.0, "score": 60.0}
        self._detail = {"pose": "crossfaded", "asr": "resubscribed", "score": "sentence-boundary"}

    def apply(self, cfg):
        self.calls.append(cfg)
        self.placement = cfg
        self._epoch = cfg.epoch
        return _Ack(ok=True, applied_ms=dict(self._applied), detail=dict(self._detail))

    def fail_l3(self, origin_ts_ms=None):
        from common.schema.placement import valve_epoch, l3_failback_placement
        self.fail_calls += 1
        epoch = valve_epoch(self._epoch)
        self._epoch = epoch
        self.placement = l3_failback_placement(epoch, origin_ts_ms=origin_ts_ms or 0.0,
                                               pose_tier="c0")
        return _Ack(ok=self.fail_l3_ok,
                    applied_ms={"pose": 300.0, "asr": 100.0, "score": 50.0},
                    detail={"pose": "crossfaded", "asr": "resubscribed",
                            "score": "sentence-boundary"})


class _Tel:
    def __init__(self):
        self.events: list = []

    def emit(self, kind, value, branch=None):
        self.events.append((kind, value))


class FakeShaper:
    def __init__(self):
        self.calls: list = []
        self.cleared = 0

    def set_profile(self, **kw):
        self.calls.append(kw)

    def clear(self):
        self.cleared += 1


def _mk(shaper=None, fail_l3_ok=True, restrictions_provider=None):
    router = FakeRouter(initial=_init_cfg(), fail_l3_ok=fail_l3_ok)
    tel = _Tel()
    ex = PlacementExecutor(router, tel, ExecutorConfig(), shaper=shaper or FakeShaper(),
                           clock=_Clock(), restrictions_provider=restrictions_provider)
    ex.adopt(_init_cfg())
    return router, tel, ex


def _init_cfg():
    from common.schema.placement import Assignment, PlacementConfig, Reason
    return PlacementConfig(epoch=42, tier="L0", assignments={
        "pose": Assignment(side="server", tier="c2", params={"fps": 15, "preset": "320x240"}),
        "asr": Assignment(side="server", tier="paraformer-large-int8"),
        "score": Assignment(side="server", tier="laya-322M"),
    }, reason=Reason.EV_PERIODIC, origin_ts_ms=0.0)


def test_stale_epoch_nack():
    router, tel, ex = _mk()
    out = ex.on_set_placement({"epoch": 42, "patch": {}})  # 同 epoch 幂等？无 last_ack → stale
    # 同 epoch 且无 last_ack：check_epoch_monotonic 拒绝 → stale_epoch
    assert out["resp"] == "nack" and out["payload"]["err"] == "stale_epoch"
    out2 = ex.on_set_placement({"epoch": 10, "patch": {}})
    assert out2["payload"]["err"] == "stale_epoch"
    assert out2["payload"]["epoch_current"] == 42


def test_same_epoch_replays_last_ack():
    router, tel, ex = _mk()
    first = ex.on_set_placement({"epoch": 43, "patch": {
        "pose": {"side": "server", "tier": "c1", "params": {"fps": 15, "preset": "320x240"}}}})
    assert first["resp"] == "ack"
    replay = ex.on_set_placement({"epoch": 43, "patch": {}})
    assert replay is first  # 幂等重放


def test_c1_violation_nack():
    router, tel, ex = _mk()
    out = ex.on_set_placement({"epoch": 44, "patch": {
        "asr": {"side": "client", "tier": "paraformer-large-int8"}}})
    assert out["resp"] == "nack"
    assert out["payload"]["err"] == "violates_C1"
    assert router.calls == []  # 未触达 router


def test_restrictions_provider_overload_allows_asr_client():
    """限制位同源：asr=overload@server（过载在 server）位下 asr→client patch 放行（回归：视图分裂曾致 ARBIT 风暴）。"""
    router, tel, ex = _mk(restrictions_provider=lambda: {"pose": None, "asr": "overload@server", "score": None})
    out = ex.on_set_placement({"epoch": 44, "patch": {
        "asr": {"side": "client", "tier": "zipformer-zh-14M-int8"}}})
    assert out["resp"] == "ack"


def test_builtin_none_restrictions_allow_asr_client():
    """未装配 provider（内建全-None，无方向位）：asr→client patch 放行——用户/初值指定归属优先。"""
    router, tel, ex = _mk()
    out = ex.on_set_placement({"epoch": 44, "patch": {
        "asr": {"side": "client", "tier": "zipformer-zh-14M-int8"}}})
    assert out["resp"] == "ack"


def test_merge_honors_patch_tier():
    """patch 携带的 tier 进复检与生效配置（回归：曾恒用 cur.tier 致 nominal 失真 → ARBIT 误判风暴）。"""
    router, tel, ex = _mk()
    out = ex.on_set_placement({"epoch": 43, "tier": "L2",
                               "patch": {"pose": {"side": "client", "tier": "c1",
                                                  "params": {"fps": 30}}}})
    assert out["resp"] == "ack"
    assert router.calls[-1].tier == "L2"


def test_merge_without_tier_keeps_cur():
    """未带 tier（控制台支路级 patch）→ 沿用 cur.tier。"""
    router, tel, ex = _mk()
    out = ex.on_set_placement({"epoch": 43, "patch": {
        "pose": {"side": "server", "tier": "c1", "params": {"fps": 15, "preset": "320x240"}}}})
    assert out["resp"] == "ack"
    assert router.calls[-1].tier == "L0"


def test_normal_patch_merges_full_cfg_and_ack_max():
    router, tel, ex = _mk()
    ex.set_offset(100.0)  # 钟差健康度照常喂（不参与 applied 计算）
    ex._clock.ms = 500.0
    out = ex.on_set_placement({"epoch": 44, "origin_ts_ms": 150.0,
                               "reason": "EV_BW_DOWN",
                               "patch": {"pose": {"side": "server", "tier": "c1",
                                                  "params": {"fps": 15, "preset": "320x240"}}}})
    assert out["resp"] == "ack" and out["payload"]["ok"]
    # applied = done(500) − origin(150) 同钟基直减 = 350（offset 不掺入；
    # 期望 250→350，原断言钉死钟差掺入的 bug 行为）
    assert out["payload"]["applied_ms"] == pytest.approx(350.0)
    assert "clock" not in out["payload"]["detail"]  # 已同步 → 无健康度标记
    assert out["payload"]["detail"]["pose"] == "crossfaded"
    assert router.calls[0].epoch == 44
    assert router.calls[0].assignments["asr"].side == "server"  # 未提及支路保持
    assert ("placement.changed", {"ok": True, "epoch": 44, "applied_ms": 350.0,
                                  "detail": out["payload"]["detail"]}) in tel.events


def test_applied_future_origin_rejected():
    """负 applied 值仅可能来自异常输入（origin 在未来）→ None + future_origin；
    offset 不再是 gate。"""
    router, tel, ex = _mk()
    ex.set_offset(0.0)  # 已同步
    ex._clock.ms = 10.0
    out = ex.on_set_placement({"epoch": 45, "origin_ts_ms": 999_999.0,
                               "patch": {"pose": {"side": "server", "tier": "c1",
                                                  "params": {"fps": 15, "preset": "320x240"}}}})
    assert out["payload"].get("applied_ms") is None
    assert out["payload"]["detail"]["clock"] == "future_origin"


def test_applied_without_offset_still_measured():
    """offset=None 只作信息性 unsynced 标记，applied 照常直减。"""
    router, tel, ex = _mk()
    ex._clock.ms = 500.0
    out = ex.on_set_placement({"epoch": 46, "origin_ts_ms": 150.0,
                               "patch": {"pose": {"side": "server", "tier": "c1",
                                                  "params": {"fps": 15, "preset": "320x240"}}}})
    assert out["payload"]["applied_ms"] == pytest.approx(350.0)
    assert out["payload"]["detail"]["clock"] == "unsynced"




def test_safety_valve_trips_once_after_3s_and_fails_l3():
    router, tel, ex = _mk()
    clock = _Clock()
    valve = SafetyValve(ex, timeout_s=3.0, clock=clock)
    valve.on_ping()
    clock.ms = 1000.0
    assert not valve.check()
    clock.ms = 3500.0  # > 3s 无 ping
    assert valve.check() is True
    assert valve.degraded and valve.trip_count == 1
    assert router.fail_calls == 1
    assert ex.placement.tier == "L3"
    assert ex.placement is router.placement  # executor 真相 = router 生效态
    assert ex.placement.assignments["pose"].tier == "c0"
    assert ex.placement.assignments["asr"].side == "client"
    assert ex.placement.assignments["score"].tier == "laya-322M"
    # degraded 期间不重复触发
    clock.ms = 6000.0
    assert valve.check() is False
    assert router.fail_calls == 1
    # 任意 placement.changed 遥测含 EV_SVR_DEAD + 高段 epoch
    pc = [v for k, v in tel.events if k == "placement.changed"]
    assert any(v["reason"] == "EV_SVR_DEAD" and v["epoch"] == 0x8000_0000 | 43 for v in pc)


def test_valve_rearm_after_link_up_and_retrip():
    router, tel, ex = _mk()
    clock = _Clock()
    valve = SafetyValve(ex, timeout_s=3.0, clock=clock)
    valve.on_ping()
    clock.ms = 4000.0
    valve.check()
    assert valve.trip_count == 1
    valve.on_link_up()  # 重连 + pong 成功 → re-arm

    assert not valve.degraded
    valve.on_ping()
    clock.ms += 4000.0
    assert valve.check() is True
    assert valve.trip_count == 2
    assert ex.epoch == 0x8000_0000 | (42 + 2)  # 每次 +1 高段单调

def test_valve_applied_syncs_fsm_hook():
    """ok 时回调 on_valve_applied（app 装配 fsm.on_valve_applied 后阀后
    FSM epoch/placement 不再脱同步）。"""
    router, tel, ex = _mk()
    seen: list = []
    ex.on_valve_applied = seen.append
    ex.trip_safety_valve()
    assert seen == [router.placement]
    assert seen[0].epoch == 0x8000_0000 | 43


def test_valve_router_failure_nack_and_no_fsm_sync():
    """router 失败 → resp=nack + exec.fail 遥测 + 不回调 on_valve_applied；
    epoch/placement 仍以 router 生效态为准。"""
    router, tel, ex = _mk(fail_l3_ok=False)
    seen: list = []
    ex.on_valve_applied = seen.append
    out = ex.trip_safety_valve()
    assert out["resp"] == "nack" and out["payload"]["ok"] is False
    assert ex.epoch == router.placement.epoch  # 真相仍对齐（含 valve epoch 采纳）
    assert seen == []  # 失败不同步 FSM
    kinds = [k for k, _ in tel.events]
    assert "exec.fail" in kinds
    assert any(k == "placement.changed" and not v["ok"] for k, v in tel.events)


def test_inject_weak_net_set_and_ttl_clear():
    router, tel, ex = _mk()
    shaper = ex._shaper

    async def go():
        out = ex.on_inject_weak_net({"rate_mbps": 2.1, "latency_ms": 5.0, "loss_pct": 0.0,
                                     "jitter_ms": 1.0, "target": "media", "ttl_s": 0.3})
        assert out["resp"] == "ack" and out["payload"]["rate_mbps"] == 2.1
        assert shaper.calls[-1] == {"rate_mbps": 2.1, "latency_ms": 5.0, "jitter_ms": 1.0,
                                    "loss_pct": 0.0}
        await asyncio.sleep(0.45)
        assert shaper.cleared == 1  # ttl 到期自动 clear

    asyncio.run(go())


def test_inject_rate_zero_clears_immediately():
    router, tel, ex = _mk()
    shaper = ex._shaper
    ex.on_inject_weak_net({"rate_mbps": 2.1, "ttl_s": 0})
    out = ex.on_inject_weak_net({"rate_mbps": 0, "ttl_s": 0})  # X 键显式解除
    assert out["payload"]["cleared"] is True
    assert shaper.cleared == 1


def test_valve_priority_over_commands_degraded_still_applies_forced():
    """安全阀 degraded 期间 SET_PLACEMENT 仍可执行（管理员强制，epoch 正常单调）。"""
    router, tel, ex = _mk()
    clock = _Clock()
    valve = SafetyValve(ex, timeout_s=3.0, clock=clock)
    valve.on_ping()
    clock.ms = 4000.0
    valve.check()
    assert valve.degraded
    out = ex.on_set_placement({"epoch": 0x8000_0000 | 44, "patch": {
        "pose": {"side": "server", "tier": "c1", "params": {"fps": 15, "preset": "320x240"}}}})
    assert out["resp"] == "ack"  # 不被 valve 阻塞
    assert ex.epoch == 0x8000_0000 | 44


def test_next_question_delegates_to_handler():
    _router, _tel, ex = _mk()
    seen: list = []
    ex.next_question_handler = lambda payload: seen.append(payload) or {
        "rubric_id": "q2", "index": 2, "total": 3}
    out = ex.on_next_question({})
    assert out["resp"] == "ack" and out["payload"]["rubric_id"] == "q2"
    assert seen == [{}]


def test_next_question_nack_when_not_assembled():
    _router, _tel, ex = _mk()
    assert ex.on_next_question({})["resp"] == "nack"


def test_next_question_nack_on_handler_error():
    _router, _tel, ex = _mk()

    def _boom(_payload):
        raise RuntimeError("bank broken")

    ex.next_question_handler = _boom
    out = ex.on_next_question({})
    assert out["resp"] == "nack" and "RuntimeError" in out["payload"]["err"]
