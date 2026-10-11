"""T1 遥测 SDK 单测：Ewma 播种、RateWindow 分位、make_event 往返、kind 校验。"""

from __future__ import annotations

import json

import pytest

from common.schema.telemetry import TelemetryEvent
from common.telemetry import Ewma, RateWindow, make_event, wire_kind


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0  # seconds

    def now_ms(self) -> float:
        return self.t * 1000.0

    def wall_ms(self) -> float:
        return (1_700_000_000.0 + self.t) * 1000.0


def test_ewma_first_sample_seeds() -> None:
    e = Ewma(0.2)
    assert e.value is None
    assert e.update(10.0) == 10.0
    assert e.value == 10.0


def test_ewma_alpha_blend() -> None:
    e = Ewma(0.2)
    e.update(10.0)
    assert e.update(20.0) == pytest.approx(12.0)
    e.update(20.0)
    assert e.value == pytest.approx(0.2 * 20 + 0.8 * 12.0)


def test_ewma_alpha_bounds() -> None:
    with pytest.raises(ValueError):
        Ewma(0.0)
    with pytest.raises(ValueError):
        Ewma(1.5)


def test_rate_window_count_and_quantile() -> None:
    w = RateWindow(cap=20)
    for i in range(1, 21):
        w.push(float(i), t_s=float(i))
    assert w.count() == 20
    assert w.quantile(0.95) == 19.0  # 最近秩：ceil(0.95*20)-1 = 18 → 第 19 小
    assert w.quantile(0.5) == 10.0  # ceil(10)-1 = 9 → 第 10 小
    assert w.quantile(1.0) == 20.0


def test_rate_window_sliding_time_window() -> None:
    w = RateWindow(window_s=1.0)
    w.push(30.0, t_s=0.0)
    w.push(60.0, t_s=0.5)
    assert w.count(now_s=0.9) == 2
    assert w.count(now_s=1.4) == 1  # 30.0(t=0.0) 已滑出窗，60.0(t=0.5) 仍在
    assert w.values(now_s=1.4) == [60.0]


def test_rate_window_quantile_empty_raises() -> None:
    w = RateWindow(cap=5)
    with pytest.raises(ValueError):
        w.quantile(0.5)


def test_make_event_roundtrip() -> None:
    c = _Clock()
    ev = make_event("client", "net.rtt_ms", {"rtt_ctrl_ms": 5.0, "rtt_data_ms": 9.0}, clock=c)
    assert ev.ts_ms == 1_000_000.0
    assert ev.wall_ts_ms == (1_700_001_000.0) * 1000.0
    assert ev.side == "client"
    assert ev.kind == "net.rtt_ms"
    blob = ev.model_dump_json()  # schema 冻结版无 to_json：统一走 pydantic 序列化
    ev2 = TelemetryEvent.model_validate_json(blob)
    assert ev2 == ev
    assert json.loads(blob)["wall_ts_ms"] == ev.wall_ts_ms


def test_make_event_kind_alias_and_reject() -> None:
    ev = make_event("server", "decider.state", {"from": "STABLE", "to": "EVALUATING"},
                    clock=_Clock())
    assert ev.kind == "fault.decider_state"  # schema 冻结别名适配
    with pytest.raises(ValueError):
        make_event("server", "bogus.kind", 1.0, clock=_Clock())


def test_make_event_clock_required() -> None:
    """B2-03②：缺 clock → 构造期 TypeError（裸 perf_counter 缺省分支已删，
    与 MonoClock 原点不同的静默错值不再可能）。"""
    with pytest.raises(TypeError):
        make_event("client", "net.rtt_ms", {"rtt_ctrl_ms": 1.0})  # type: ignore[call-arg]


def test_wire_kind_table() -> None:
    assert wire_kind("exec.ack") == "fault.exec_ack"
    assert wire_kind("net.rtt_ms") == "net.rtt_ms"
    assert wire_kind("fault.custom_thing") == "fault.custom_thing"
    with pytest.raises(ValueError):
        wire_kind("decider.state2")
