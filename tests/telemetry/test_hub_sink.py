"""hub 扇出/慢消费者、jsonl 落盘轮转、run_id 三级优先级、summary 冻结列。"""

from __future__ import annotations

import csv
import json

import pytest

from common.schema.telemetry import TelemetryEvent
from common.telemetry import make_event
from tests.conftest import FakeClock
from server.telemetry_sink import (
    SUMMARY_COLUMNS,
    JsonlWriter,
    SummaryAggregator,
    TelemetryHub,
    resolve_run_id,
)


def _ev(kind: str, value, seq: int = 0) -> TelemetryEvent:
    return make_event("client", kind, value, seq=seq, clock=FakeClock())  # clock 必填


async def test_hub_fanout_two_subscribers() -> None:
    hub = TelemetryHub()
    q1, q2 = hub.subscribe(), hub.subscribe({"net.bw_probe"})
    ev = _ev("net.rtt_ms", {"rtt_ctrl_ms": 5.0})
    await hub.publish(ev)
    hub.inject(ev)
    assert q1.qsize() == 2
    assert q2.qsize() == 0  # kinds 过滤
    ev_b = _ev("net.bw_probe", {"ewma_mbps": 3.0})
    await hub.publish(ev_b)
    assert q2.qsize() == 1
    assert (await q2.get()) == ev_b
    hub.unsubscribe(q1)
    hub.unsubscribe(q2)
    assert hub.subscriber_count == 0


async def test_hub_slow_consumer_drops_oldest() -> None:
    hub = TelemetryHub()
    q = hub.subscribe()
    for i in range(hub._max_queue + 10):  # 超额 10 条
        hub.inject(_ev("host.cpu_pct", 1.0 + i, seq=i))
    assert q.qsize() == hub._max_queue
    assert hub.dropped == 10
    first = await q.get()
    assert first.seq == 10  # 最老 10 条被丢


def test_jsonl_lines_match_model_dump(tmp_path) -> None:
    w = JsonlWriter(tmp_path)
    w.begin_run("r1")
    evs = [_ev("net.rtt_ms", {"rtt_ctrl_ms": 1.0}, seq=i) for i in range(3)]
    for ev in evs:
        w.append(ev)
    w.flush()
    lines = (tmp_path / "r1" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    # 首行 $run.marker 信封，后三行 = model_dump_json
    assert json.loads(lines[0])["kind"] == "$run.marker"
    assert [json.loads(l)["seq"] for l in lines[1:]] == [0, 1, 2]
    for ev, l in zip(evs, lines[1:]):
        assert l == ev.model_dump_json()
    w.close()


def test_resolve_run_id_priority() -> None:
    assert resolve_run_id("env-id", "explicit-id") == "explicit-id"
    assert resolve_run_id("env-id", None) == "env-id"
    auto = resolve_run_id(None, None)
    assert auto.endswith("_local") and "T" in auto


def test_jsonl_begin_twice_two_complete_dirs(tmp_path) -> None:
    w = JsonlWriter(tmp_path)
    w.begin_run("run-a")
    w.append(_ev("net.rtt_ms", {"rtt_ctrl_ms": 2.0}))
    w.begin_run("run-b")
    w.append(_ev("net.rtt_ms", {"rtt_ctrl_ms": 3.0}))
    w.end_run("run-b", meta={"config_sha256": "x"})
    w.flush()
    a_lines = (tmp_path / "run-a" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    b_lines = (tmp_path / "run-b" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(a_lines) == 2  # marker + 1 事件
    assert any("$summary_final" in l for l in b_lines)
    assert (tmp_path / "run-b" / "meta.json").exists()
    meta = json.loads((tmp_path / "run-b" / "meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == "run-b"
    assert w.run_id is None  # END 后等待下一个 BEGIN


def test_jsonl_env_run_id_fallback(tmp_path) -> None:
    w = JsonlWriter(tmp_path, env_run_id="from-env")
    rid = w.begin_run()
    assert rid == "from-env"
    w.close()


def test_summary_columns_frozen(tmp_path) -> None:
    agg = SummaryAggregator(tmp_path)
    agg.on_event(_ev("net.rtt_ms", {"rtt_ctrl_ms": 10.0, "rtt_data_ms": 20.0}))
    agg.close()
    with (tmp_path / "summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert tuple(rows[0]) == SUMMARY_COLUMNS
    assert len(SUMMARY_COLUMNS) == 17


def test_summary_synthetic_p50_p95(tmp_path) -> None:
    agg = SummaryAggregator(tmp_path, window_s=30.0)
    for i, ms in enumerate([10, 20, 30, 40, 100, 200, 300, 400, 500, 600]):
        agg.on_event(make_event("client", "net.rtt_ms", {"rtt_ctrl_ms": float(ms)},
                                seq=i, clock=FakeClock()))
    agg.close()  # Windows 句柄必须释放，否则 tmp 清理失败


def test_summary_window_rollup(tmp_path) -> None:
    from common.schema.telemetry import TelemetryEvent

    base = 1_000.0

    def ev_at(kind, value, ts_ms, seq=0):
        return TelemetryEvent(seq=seq, ts_ms=ts_ms, wall_ts_ms=ts_ms, side="client",
                              kind=kind, value=value)

    agg2 = SummaryAggregator(tmp_path / "w2", window_s=30.0)
    for i, ms in enumerate([10, 20, 30, 40, 100, 200, 300, 400, 500, 600]):
        agg2.on_event(ev_at("net.rtt_ms", {"rtt_ctrl_ms": float(ms)}, base + i * 1000, seq=i))
    agg2.on_event(ev_at("net.bw_probe", {"ewma_mbps": 2.0}, base + 11_000))
    agg2.on_event(ev_at("pose.fps", {"fps": 25.0}, base + 12_000))
    agg2.on_event(ev_at("asr.rtf", {"rtf_ewma": 0.4}, base + 13_000))
    agg2.on_event(ev_at("score.infer_ms", {"infer_ms": 120.0}, base + 14_000))
    agg2.on_event(ev_at("placement.changed",
                        {"ok": True, "epoch": 7, "applied_ms": 210.0}, base + 15_000))
    agg2.on_event(ev_at("placement.changed", {"ok": False, "epoch": 6}, base + 16_000))
    agg2.close()
    with (tmp_path / "w2" / "summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    hdr, row = rows[0], rows[1]
    d = dict(zip(hdr, row))
    assert d["rtt_p50_ms"] == "100.0"  # 最近秩：ceil(0.5*10)=5 → 第 5 小 = 100
    assert d["rtt_p95_ms"] == "600.0"
    assert d["bw_mean_mbps"] == "2.0"
    assert d["fps_p50"] == "25.0"
    assert d["rtf_mean"] == "0.4"
    assert d["laya_p95_ms"] == "120.0"
    assert d["applied_ms_min"] == "210.0"
    assert d["switch_count"] == "1"
    assert d["epoch_last"] == "7"
    assert d["n_epoch_reject"] == "1"


def test_summary_bw_probe_none_ewma_skipped(tmp_path) -> None:
    """bw_probe 带宽未测得时 ewma_mbps=None：跳过采样不崩溃（回归：float(None) 致 sink 每秒报错）。"""
    from common.schema.telemetry import TelemetryEvent

    def ev_at(kind, value, ts_ms):
        return TelemetryEvent(seq=0, ts_ms=ts_ms, wall_ts_ms=ts_ms, side="client",
                              kind=kind, value=value)

    agg = SummaryAggregator(tmp_path)
    agg.on_event(ev_at("net.bw_probe", {"ewma_mbps": 2.0}, 1000))
    agg.on_event(ev_at("net.bw_probe", {"ewma_mbps": None}, 2000))
    agg.on_event(ev_at("net.bw_probe", {"ewma_mbps": 4.0}, 3000))
    agg.close()
    with (tmp_path / "summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert float(rows[0]["bw_mean_mbps"]) == pytest.approx(3.0)  # None 未混入窗口


def test_jsonl_append_autobegin(tmp_path) -> None:
    w = JsonlWriter(tmp_path)
    w.append(_ev("host.cpu_pct", 3.0))  # 未 BEGIN → 自动 run_id
    w.flush()
    assert w.run_id is not None
    w.close()


def test_jsonl_flush_batching(tmp_path) -> None:
    w = JsonlWriter(tmp_path)
    w.begin_run("rb")
    w.append(_ev("host.cpu_pct", 1.0))
    w.append(_ev("host.cpu_pct", 2.0))
    w.flush_if_due()  # <1s 不会强制刷，但 flush() 必须
    w.flush()
    lines = (tmp_path / "rb" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    w.close()
