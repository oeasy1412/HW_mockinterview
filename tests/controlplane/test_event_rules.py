"""事件规则单测：每规则触发/抖动/恢复对/立即型 + 优先级排序 + 限制位（全表）。"""

from __future__ import annotations

import pytest

from client.control.events import EventRules, SignalSample, Thresholds

TH = Thresholds()


def _mk(tier: str = "L1") -> EventRules:
    return EventRules(TH, lambda: tier)


def _s(now, **kw) -> SignalSample:
    return SignalSample(now_s=now, **kw)


def test_bw_down_triggers_after_hold_once() -> None:
    r = _mk("L0")  # 下界 6.5
    for i in range(99):  # 9.9s < 10s 窗
        r.update(_s(i * 0.1, bw_mbps=5.0))
        assert r.poll_rising_edges() is None or i >= 99
    r.update(_s(10.0, bw_mbps=5.0))
    assert r.poll_rising_edges() == "EV_BW_DOWN"
    assert r.poll_rising_edges() is None  # latch：持续成立不重发


def test_bw_down_jitter_resets_window() -> None:
    r = _mk("L0")
    for i in range(50):
        r.update(_s(i * 0.1, bw_mbps=5.0))
    r.update(_s(5.0, bw_mbps=7.0))  # 窗内失效 → 复位
    for i in range(10):
        r.update(_s(5.1 + i * 0.1, bw_mbps=5.0))
    assert r.poll_rising_edges() is None  # 未满新窗


def test_bw_down_tier_dependent_bounds() -> None:
    r = _mk("L1")  # 下界 1.2
    for i in range(101):
        r.update(_s(i * 0.1, bw_mbps=1.0))
    assert r.poll_rising_edges() == "EV_BW_DOWN"
    # L2 下界 0.15
    r2 = _mk("L2")
    for i in range(101):
        r2.update(_s(i * 0.1, bw_mbps=0.1))
    assert r2.poll_rising_edges() == "EV_BW_DOWN"
    # L3 无降界（已最低）
    r3 = _mk("L3")
    for i in range(101):
        r3.update(_s(i * 0.1, bw_mbps=0.01))
    assert r3.poll_rising_edges() is None


def test_bw_up_threshold_bounds() -> None:
    # L1→L0 升界 >8
    r = _mk("L1")
    for i in range(101):
        r.update(_s(i * 0.1, bw_mbps=8.5))
    assert r.poll_rising_edges() == "EV_BW_UP"
    # L2→L1 升界 >4（定稿）
    r2 = _mk("L2")
    for i in range(101):
        r2.update(_s(i * 0.1, bw_mbps=4.5))
    assert r2.poll_rising_edges() == "EV_BW_UP"
    # L3→L2 升界 >0.5
    r3 = _mk("L3")
    for i in range(101):
        r3.update(_s(i * 0.1, bw_mbps=0.6))
    assert r3.poll_rising_edges() == "EV_BW_UP"
    # L0 无上界
    r4 = _mk("L0")
    for i in range(101):
        r4.update(_s(i * 0.1, bw_mbps=25.0))
    assert r4.poll_rising_edges() is None


def test_backlog_frames_or_bytes_and_recovery_resets_latch() -> None:
    r = _mk()
    for i in range(11):  # 3 帧 持 1s
        r.update(_s(i * 0.1, backlog_frames=3, backlog_bytes=10))
    assert r.poll_rising_edges() == "EV_BACKLOG"
    # 持续成立不重发
    r.update(_s(1.2, backlog_frames=4, backlog_bytes=10))
    assert r.poll_rising_edges() is None
    # 恢复 <1 帧持 5s → 仅复位 latch（无恢复事件）
    for i in range(51):
        r.update(_s(2.0 + i * 0.1, backlog_frames=0, backlog_bytes=0))
    assert r.pending() == []
    # 再次积压 → 可再触发
    for i in range(11):
        r.update(_s(8.0 + i * 0.1, backlog_frames=5, backlog_bytes=0))
    assert r.poll_rising_edges() == "EV_BACKLOG"


def test_backlog_bytes_threshold() -> None:
    r = _mk()
    for i in range(11):
        r.update(_s(i * 0.1, backlog_frames=1, backlog_bytes=262144))  # ≥256KB
    assert r.poll_rising_edges() == "EV_BACKLOG"


def test_rtt_up_down_pair() -> None:
    r = _mk()
    for i in range(51):  # 200ms 持 5s
        r.update(_s(i * 0.1, rtt_ms=250.0))
    assert r.poll_rising_edges() == "EV_RTT_UP"
    r.update(_s(5.2, rtt_ms=250.0))
    assert r.poll_rising_edges() is None
    for i in range(101):  # 恢复 <80 持 10s
        r.update(_s(5.3 + i * 0.1, rtt_ms=50.0))
    assert r.poll_rising_edges() == "EV_RTT_DOWN"


def test_dev_overload_pose_fps() -> None:
    r = _mk()
    for i in range(31):  # fps<18 持 15s
        r.update(_s(i * 0.5, fps=15.0))
    assert r.poll_rising_edges() == "EV_DEV_OVERLOAD:pose"
    assert r.restrictions()["pose"] == "overload"
    # 恢复 fps>22 持 30s
    for i in range(121):
        r.update(_s(16.0 + i * 0.5, fps=28.0))
    assert r.poll_rising_edges() == "EV_DEV_RECOVER:pose"
    assert r.restrictions()["pose"] is None


def test_dev_overload_asr_ewma_and_p95_immediate() -> None:
    r = _mk()
    for i in range(51):  # rtf_ewma>0.9 持 5s
        r.update(_s(i * 0.1, rtf_ewma=0.95))
    assert r.poll_rising_edges() == "EV_DEV_OVERLOAD:asr"
    # 立即型：p95>1.0 零持续窗（新 latch 周期）
    r2 = _mk()
    r2.update(_s(0.0, rtf_p95=1.2))
    assert r2.poll_rising_edges() == "EV_DEV_OVERLOAD:asr"
    # 恢复 rtf_ewma<0.5 持 30s
    for i in range(301):
        r.update(_s(5.2 + i * 0.1, rtf_ewma=0.4))
    assert r.poll_rising_edges() == "EV_DEV_RECOVER:asr"


def test_asr_restriction_carries_overloaded_side() -> None:
    """asr 限制位带过载方向（overload@生效侧）：仲裁据此定逃离方向。"""
    r = _mk()
    for i in range(51):
        r.update(_s(i * 0.1, rtf_ewma=0.95, asr_side="server"))
    assert r.poll_rising_edges() == "EV_DEV_OVERLOAD:asr"
    assert r.restrictions()["asr"] == "overload@server"
    r2 = _mk()
    r2.update(_s(0.0, rtf_p95=1.2, asr_side="client"))
    assert r2.poll_rising_edges() == "EV_DEV_OVERLOAD:asr"
    assert r2.restrictions()["asr"] == "overload@client"


def test_dev_overload_score_sentence_streaks() -> None:
    r = _mk()
    r.update(_s(0.0, laya_ms=520.0, laya_over_streak=2))  # 未满 3 句
    assert r.poll_rising_edges() is None
    r.update(_s(0.5, laya_ms=530.0, laya_over_streak=3))  # 持 3 句 → 立即（0 窗）
    assert r.poll_rising_edges() == "EV_DEV_OVERLOAD:score"
    assert r.restrictions()["score"] == "overload"
    for i in range(11):  # <200 持 10 句
        r.update(_s(1.0 + i, laya_ms=150.0, laya_under_streak=10))
    assert r.poll_rising_edges() == "EV_DEV_RECOVER:score"
    assert r.restrictions()["score"] is None


def test_svr_overload_three_conditions_and_hold() -> None:
    r = EventRules(TH, lambda: "L1", svr_pose_baseline_ms=10.0)
    # laya_svr>500 持 5s
    for i in range(51):
        r.update(_s(i * 0.1, laya_svr_ms=600.0))
    assert r.poll_rising_edges() == "EV_SVR_OVERLOAD"
    # 2×基线
    r2 = EventRules(TH, lambda: "L1", svr_pose_baseline_ms=10.0)
    for i in range(51):
        r2.update(_s(i * 0.1, pose_svr_ms=25.0))
    assert r2.poll_rising_edges() == "EV_SVR_OVERLOAD"
    # 网关积压
    r3 = EventRules(TH, lambda: "L1")
    for i in range(51):
        r3.update(_s(i * 0.1, svr_backlog_bytes=300_000))
    assert r3.poll_rising_edges() == "EV_SVR_OVERLOAD"
    # 基线未注入 → pose 条件休眠
    r4 = EventRules(TH, lambda: "L1")
    for i in range(51):
        r4.update(_s(i * 0.1, pose_svr_ms=99.0))
    assert r4.poll_rising_edges() is None


def test_priority_ordering_with_pending() -> None:
    r = _mk("L0")
    # 同 tick：BW_DOWN + RTT_UP + DEV_RECOVER:pose 同时成立
    for i in range(121):
        r.update(_s(i * 0.5, bw_mbps=5.0, rtt_ms=250.0, fps=30.0))
    assert r.poll_rising_edges() == "EV_BW_DOWN"  # BACKLOG > BW_DOWN
    assert r.poll_rising_edges() == "EV_RTT_UP"   # DEV_OVERLOAD 未成立时 RTT_UP 先于 BW_UP
    rest = r.pending()
    assert "EV_DEV_RECOVER:pose" in rest
    r.clear_pending()
    assert r.pending() == []


def test_restrictions_initial_all_none() -> None:
    r = _mk()
    assert r.restrictions() == {"pose": None, "asr": None, "score": None,
                                "host_overload": None, "bat_low": None}


def test_signal_missing_dormant() -> None:
    r = _mk()
    for i in range(200):
        r.update(_s(i * 0.1))
    assert r.poll_rising_edges() is None
    assert r.restrictions() == {"pose": None, "asr": None, "score": None,
                                "host_overload": None, "bat_low": None}


def test_host_overload_triggers_holds_and_recovers() -> None:
    r = _mk()
    for i in range(100):  # 9.9s < 10s 窗
        r.update(_s(i * 0.1, cpu_pct=90.0))
    assert r.poll_rising_edges() is None
    r.update(_s(10.0, cpu_pct=90.0))
    assert r.poll_rising_edges() == "EV_HOST_OVERLOAD"
    assert r.restrictions()["host_overload"] == "host_overload"
    # 迟滞带 70~85：不复位也不重触发
    r.update(_s(11.0, cpu_pct=75.0))
    assert r.poll_rising_edges() is None
    assert r.restrictions()["host_overload"] == "host_overload"
    # 恢复：cpu<70 持 30s → 清位
    for i in range(301):  # 11.1 ~ 41.1
        r.update(_s(11.1 + i * 0.1, cpu_pct=60.0))
    assert r.restrictions()["host_overload"] is None


def test_bat_low_triggers_none_dormant_and_recovers() -> None:
    r = _mk()
    for i in range(100):
        r.update(_s(i * 0.1, bat_pct=15.0))
    assert r.poll_rising_edges() is None
    r.update(_s(10.0, bat_pct=15.0))
    assert r.poll_rising_edges() == "EV_BAT_LOW"
    assert r.restrictions()["bat_low"] == "bat_low"
    # 迟滞带 20~30：不恢复
    r.update(_s(11.0, bat_pct=25.0))
    assert r.restrictions()["bat_low"] == "bat_low"
    # 恢复：>30 持 30s → 清位
    for i in range(301):
        r.update(_s(11.1 + i * 0.1, bat_pct=40.0))
    assert r.restrictions()["bat_low"] is None


def test_bat_missing_dormant() -> None:
    r = _mk()
    for i in range(120):
        r.update(_s(i * 0.1, bat_pct=None))
    assert r.poll_rising_edges() is None
    assert r.restrictions()["bat_low"] is None


def test_bw_down_recovery_cycle_via_tier_change() -> None:
    """降档后 tier 变化 → 下界变化 → 条件失效 → latch 复位（自然迟滞）。"""
    box = {"tier": "L0"}
    r = EventRules(TH, lambda: box["tier"])
    for i in range(101):
        r.update(_s(i * 0.1, bw_mbps=5.0))
    assert r.poll_rising_edges() == "EV_BW_DOWN"
    box["tier"] = "L1"  # FSM 降档后 → 5.0 > 1.2 → 条件失效复位
    for i in range(10):
        r.update(_s(10.2 + i * 0.1, bw_mbps=5.0))
    assert r.poll_rising_edges() is None  # L1 下无新事件
    assert r._rules["EV_BW_DOWN"].latched is False
