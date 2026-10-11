"""装配级回归（P0-A harness；全仓首个真 ClientApp 组件图测试）。

Harness：ClientApp 完整构造（采集/链路均为懒连接，不 start()；不开事件循环）。
命令路径复刻 FSM 线程消化序：clink.command_q → _drain_commands（fsm.on_command →
patch_q）→ _drain_patches（executor → fsm.on_ack）。fut 信封 = on_command 的受理
回执；执行真相（executor/fsm placement、router faults）在 _command 返回后即终态
（drain 同步完成）。

覆盖（05 计划 P0-A 验收 T1-T3）：
- T1 test_valve_trip_then_force_tier_acks_within_3s：安全阀 trip → FORCE_TIER 3s 内
  受理且生效；fsm.epoch ≥ 0x8000_0000；placement=L3 形态（F2 接线 + F5 hello 出口）。
- T2 test_router_rollback_keeps_executor_truth：pose 迁移 800ms 硬上限回滚路径 →
  executor.placement 与 router.placement 一致，未生效档位不进 FSM/公告。
- T3 test_hello_ack_after_valve_keeps_high_epoch：阀后重连 server 仅知低位 epoch →
  merge 不降级、后续 patch 不被 stale_epoch nack。
"""

from __future__ import annotations

import concurrent.futures
import time

import pytest

from client.app import ClientApp, ClientConfig
from common.schema.placement import EPOCH_VALVE_BIT

INITIAL_EPOCH = 7


class _StubPoseBackend:
    """pose_local["c0"] 预置桩（避免测试期真实 mediapipe 冷建；router 仅需非空项）。"""

    tier = "c0"
    last_infer_ms = 0.0

    def reset(self) -> None:
        pass

    def estimate(self, frame):  # noqa: ANN001 - 测试桩
        return None

    def close(self) -> None:
        pass


def _cfg() -> ClientConfig:
    # 初始 = L2 形态（pose 本地 c1）：安全阀 L3 迁移走同侧 tier 切换即可达成——
    # harness 无 feed_frame 驱动，跨端 pose 迁移必被 800ms 窗口判败（那是 T2 的用例）
    return ClientConfig(
        session_label="assembly",
        placement={
            "epoch": INITIAL_EPOCH,
            "tier": "L2",
            "reason": "EV_PERIODIC",
            "origin_ts_ms": 0.0,
            "assignments": {
                "pose": {"side": "client", "tier": "c1", "params": {"fps": 30}},
                "asr": {"side": "server", "tier": "paraformer-large-int8"},
                "score": {"side": "server", "tier": "laya-322M"},
            },
        },
        camera={"device": "null"},
        mic={"device": "null"},
    )


@pytest.fixture(scope="module")
def app() -> ClientApp:
    app = ClientApp(_cfg())
    app.router.pose_local.setdefault("c0", _StubPoseBackend())
    return app


def _command(app: ClientApp, cmd: str, payload: dict) -> dict:
    """生产命令路径（ControlLink._dispatch_command 的落库半区 + FSM 线程消化）。"""
    fut: concurrent.futures.Future = concurrent.futures.Future()
    app.clink.command_q.put(({"cmd": cmd, "payload": payload}, fut))
    app._drain_commands()
    app._drain_patches()
    return fut.result(timeout=5.0)


def test_valve_trip_then_force_tier_acks_within_3s(app: ClientApp) -> None:
    t0 = time.monotonic()
    app.executor.trip_safety_valve()  # 安全阀触发（watchdog.check 的同一生产入口）
    valve_epoch = EPOCH_VALVE_BIT | (INITIAL_EPOCH + 1)
    # F2 接线生效：FSM epoch/placement 同步（修复前 on_valve_applied 生产零调用 → 脱同步）
    assert app.fsm.epoch == valve_epoch
    assert app.executor.epoch == valve_epoch
    assert app.executor.placement.tier == "L3"
    assert app.executor.placement is app.router.placement  # F3：真相 = router 生效态
    l3 = app.executor.placement.assignments
    assert (l3["pose"].side, l3["pose"].tier) == ("client", "c0")
    assert l3["asr"].side == "client" and l3["score"].side == "client"
    # F5：hello 出口 = executor 已生效真相（阀后重连不降级）
    assert app.clink._hello()["epoch"] == valve_epoch
    # 命令路径：阀后 FORCE_TIER 3s 内受理且生效（高段 epoch 继续单调，不被 stale 拒）
    r = _command(app, "FORCE_TIER", {"tier": "L2", "ttl_s": 0})
    assert r["resp"] == "ack"
    assert time.monotonic() - t0 < 3.0
    assert app.fsm.epoch == valve_epoch + 1 >= EPOCH_VALVE_BIT
    assert app.executor.placement.assignments["pose"].tier == "c1"
    assert app.executor.placement is app.router.placement


def test_router_rollback_keeps_executor_truth(app: ClientApp) -> None:
    """pose 跨端迁移无 feed 驱动 → router 800ms 硬上限判败回滚；executor 真相随
    router（F3），FSM 走 nack 重评估且不采纳未生效档位，epoch 单调不回退。"""
    prev_epoch = app.fsm.epoch
    r = _command(app, "SET_PLACEMENT", {
        "patch": {"pose": {"side": "server", "tier": "c2",
                           "params": {"fps": 15, "preset": "320x240"}}},
        "reason": "EV_MANUAL"})
    assert r["epoch"] == prev_epoch + 1  # 命令按单调 epoch 受理
    assert app.router.faults["pose_window_timeout"] >= 1  # 800ms 窗口判败回滚实跑
    assert app.executor.placement is app.router.placement  # 真相一致（F3）
    assert app.fsm.state == "EVALUATING"  # 执行 nack → 重评估
    assert app.fsm.placement.assignments["pose"].side == "client"  # 未生效档位不公告
    assert app.fsm.epoch == prev_epoch + 1  # 单调采纳，不回退


def test_hello_ack_after_valve_keeps_high_epoch(app: ClientApp) -> None:
    """阀后重连：server 已知低位 epoch → merge_epoch 保高不降级；后续同侧 patch
    不被 stale_epoch nack。"""
    low = app.fsm.epoch
    assert low >= EPOCH_VALVE_BIT
    app.fsm.on_hello_ack({"epoch": 3})
    assert app.fsm.epoch == low  # 高位不再回低位
    r = _command(app, "SET_PLACEMENT", {
        "patch": {"pose": {"side": "client", "tier": "c0",
                           "params": {"fps": 30, "preset": "640x480"}}},
        "reason": "EV_MANUAL"})
    assert r["resp"] == "ack"
    assert app.executor.placement.assignments["pose"].tier == "c0"
    assert app.executor.placement is app.router.placement


def test_ui_announcement_and_camera_preset_match_effective_placement(app: ClientApp) -> None:
    """B2-08 T4（02-client P1-8 断言②）：patch ack 后 UI 公告 placement 与
    router.snapshot（生效真相）一致；相机预设读到生效档。
    同侧 tier 切换（无 feed 驱动也必 ack；跨端迁移是 T2 的用例）——目标取与
    FSM 现况不同的同侧档，保证 patch 真发（空 diff = no-op 无公告）。"""
    # 先把相机预设打到与生效档无关的发散态，断言才有判别力
    app.camera.apply_preset(320, 240, 15)
    app._cam_preset = (320, 240, 15)

    frames: list[dict] = []
    orig_publish = app._bus.publish
    app._bus.publish = frames.append  # 捕获 UI 公告（_publish_placement 经此出）
    try:
        pose_tier = app.fsm.placement.assignments["pose"].tier
        target = "L3" if pose_tier != "c0" else "L2"
        r = _command(app, "FORCE_TIER", {"tier": target, "ttl_s": 0})
    finally:
        app._bus.publish = orig_publish
    assert r["resp"] == "ack"

    # ① 执行真相 = router 生效态（F3 保持），公告读 executor —— 三者一致
    assert app.executor.placement is app.router.placement
    ann = [f for f in frames if f.get("type") == "placement"]
    assert ann, "patch ack 后未收到 placement 公告"
    last = ann[-1]
    snap = app.router.snapshot()
    assert last["epoch"] == snap["epoch"] == app.executor.epoch
    assert last["tier"] == target
    for branch, info in last["branches"].items():
        rt = snap["branches"][branch]
        assert info["tier"] == rt["tier"]
        assert info["backend"] == ("local" if rt["backend"] == "client" else "remote")
    # ② 相机预设读到生效档：期望值从生效 placement 的 pose params 导出
    pose_params = app.executor.placement.assignments["pose"].params or {}
    preset = pose_params.get("preset")
    w, h = (int(x) for x in str(preset).lower().split("x")) if preset else (320, 240)
    assert app._cam_preset == (w, h, 30)
    assert app.camera._fps == 30
