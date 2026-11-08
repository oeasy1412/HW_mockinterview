"""决策快照（decision.snapshot）全链路单测：wire_kind 注册、FSM 发射、hub 扇出、jsonl 落盘含全部字段。"""

from __future__ import annotations

import json

from common.schema.telemetry import TelemetryEvent
from common.telemetry import make_event, wire_kind
from common.util.clock import MonoClock
from server.telemetry_sink import JsonlWriter, TelemetryHub, format_decision_snapshot

from ..controlplane.test_fsm import _Clock, _Env


def test_wire_kind_decision_snapshot_registered() -> None:
    """decision.snapshot 审计 kind 经别名表映射为 fault.decision_snapshot（fault.* 开放前缀）。"""
    assert wire_kind("decision.snapshot") == "fault.decision_snapshot"
    ev = make_event("client", "decision.snapshot",
                    {"tier": "L3", "reason": "EV_PERIODIC"}, clock=MonoClock())
    assert ev.kind == "fault.decision_snapshot"


def test_fsm_emits_snapshot_in_stable_every_period() -> None:
    """STABLE 态每 5s 发一条快照，字段全取自 SignalView；非 STABLE 不发。"""
    env = _Env()
    env.hub.fps_v = 24.3
    env.hub.bl = (0, 0)
    # 周期评估默认从 0 起 5s 一拍；把 periodic_last 推到 7500，避免与快照上拍重叠
    env.fsm.periodic_last_ms = 7500
    env.clock.ms = 7500
    env.fsm.step()  # STABLE 且快照到期 → 发一条
    snaps = [e for e in env.events if e[0] == "decision.snapshot"]
    assert len(snaps) == 1
    v = snaps[0][1]
    assert v == {"tier": "L0", "reason": None, "fps": 24.3, "bw_mbps": 10.0,
                 "rtt_ms": 40.0, "backlog_bytes": 0}
    env.clock.ms = 7500 + 4900
    env.fsm.step()  # 未到 5s：不重发
    assert len(snaps) == 1
    env.fsm.periodic_last_ms = 12500  # 周期评估让拍：本 tick 只发快照
    env.clock.ms = 7500 + 5000
    env.fsm.step()  # 快照到期 → 再发一条
    assert len([e for e in env.events if e[0] == "decision.snapshot"]) == 2
    env.rules.events.append("EV_PERIODIC")  # 上升沿 → EVALUATING：不发快照
    env.clock.ms = 17500
    env.fsm.step()
    assert len([e for e in env.events if e[0] == "decision.snapshot"]) == 2


def _snap_ev(seq: int = 0, **overrides) -> TelemetryEvent:
    value = {"tier": "L3", "reason": "EV_PERIODIC", "fps": 24.3, "bw_mbps": 3.21,
             "rtt_ms": 45.0, "backlog_bytes": 0}
    value.update(overrides)
    return make_event("client", "decision.snapshot", value, seq=seq, clock=_Clock())


async def test_snapshot_flows_hub_to_jsonl(tmp_path) -> None:
    """emit→hub→sink 落盘：jsonl 行含全部字段；None 字段原样为 null。"""
    hub = TelemetryHub()
    q = hub.subscribe()
    ev = _snap_ev(seq=3)
    hub.inject(ev)
    got = q.get_nowait()
    assert got.kind == "fault.decision_snapshot"
    assert got.value["backlog_bytes"] == 0

    none_ev = _snap_ev(seq=4, fps=None, bw_mbps=None, rtt_ms=None, backlog_bytes=None)
    hub.inject(none_ev)

    w = JsonlWriter(tmp_path)
    w.begin_run("snap-test")
    w.append(got)
    w.append(q.get_nowait())
    w.close()
    lines = [json.loads(s) for s in
             (tmp_path / "snap-test" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if not ln["kind"].startswith("$")]  # 跳过 sink 私有信封行
    assert [ln["kind"] for ln in lines] == ["fault.decision_snapshot"] * 2
    assert lines[0]["value"] == {"tier": "L3", "reason": "EV_PERIODIC", "fps": 24.3,
                                 "bw_mbps": 3.21, "rtt_ms": 45.0, "backlog_bytes": 0}
    assert (lines[1]["value"]["fps"], lines[1]["value"]["backlog_bytes"]) == (None, None)


def test_format_decision_snapshot_none_fields() -> None:
    """摘要行：None 显示"—"，积压换算 KB，档位与原因收尾。"""
    assert (format_decision_snapshot(_snap_ev().value)
            == "决策快照: fps=24.3 bw=3.21Mbps rtt=45ms 积压=0KB → L3 (EV_PERIODIC)")
    assert (format_decision_snapshot(_snap_ev(fps=None, bw_mbps=None, rtt_ms=None,
                                              backlog_bytes=None, tier=None, reason=None).value)
            == "决策快照: fps=— bw=— rtt=— 积压=— → ? (—)")


def test_snapshot_backlog_kb_rounding() -> None:
    v = _snap_ev(backlog_bytes=4096).value
    assert "积压=4KB" in format_decision_snapshot(v)
