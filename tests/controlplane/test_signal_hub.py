"""信号枢纽单测：SignalHub 六信号（合成序列）、心跳判定、快照组装、MonitoredBackend 钩子。"""

from __future__ import annotations

import pytest

from client.control.monitor import SignalHub, r_bps, pose_r_mbps
from client.monitor import MonitoredBackend, TelemetryClient
from common.schema.placement import Assignment, PlacementConfig, Reason
from common.telemetry import make_event
from common.util.clock import MonoClock


class _Clock:
    def __init__(self) -> None:
        self.ms = 0.0

    def now_ms(self) -> float:
        return self.ms

    def wall_ms(self) -> float:
        return 1.7e12 + self.ms


def _placement(pose=("server", "c2"), asr=("server", "paraformer-large-int8"),
               score=("server", "laya-322M"), epoch=1) -> PlacementConfig:
    fps = {"c2": 15, "c1": 15, "c0": 30}[pose[1]]
    params: dict = {"fps": fps}
    # schema 冻结校验器：fps=15 ⟹ preset 只能 320x240（与 L0 640x480 预设冲突，
    # 以 schema 为准 → fps15 不带 preset）
    if pose[0] == "client" and pose[1] == "c0":
        params["preset"] = "640x480"
    return PlacementConfig(
        epoch=epoch, tier=None,
        assignments={
            "pose": Assignment(side=pose[0], tier=pose[1], params=params),
            "asr": Assignment(side=asr[0], tier=asr[1]),
            "score": Assignment(side=score[0], tier=score[1]),
        },
        reason=Reason.EV_MANUAL, origin_ts_ms=0.0)


def test_rtt_dual_source_max() -> None:
    c = _Clock()
    hub = SignalHub(placement_provider=_placement, clock=c)
    for i in range(20):
        hub.on_pong(5.0)
        hub.on_rtt_data(180.0)
        c.ms += 100
    # 控制面 EWMA 收敛于 5，数据面于 ~180 → 取 max 双源
    assert hub.rtt_ctrl_ewma() == pytest.approx(5.0, abs=0.5)
    assert hub.rtt_data_ewma() > 150.0
    assert hub.rtt_ewma() == pytest.approx(hub.rtt_data_ewma())
    # 单源缺失取另一源
    hub2 = SignalHub(placement_provider=_placement, clock=_Clock())
    hub2.on_pong(7.0)
    assert hub2.rtt_ewma() == 7.0


def test_rtt_single_over_1s_counts_miss_not_ewma() -> None:
    hub = SignalHub(placement_provider=_placement, clock=_Clock())
    hub.on_pong(1500.0)  # >1s → miss 不入 EWMA
    assert hub._rtt_ctrl.value is None
    assert hub._miss == 1


def test_heartbeat_dead_three_misses_then_alive() -> None:
    c = _Clock()
    hub = SignalHub(heartbeat_timeout_s=3.0, placement_provider=_placement, clock=c)
    hub.on_control_ws(True)
    assert not hub.heartbeat_dead
    hub.on_pong(10.0)
    for _ in range(3):
        hub.on_ping_miss()
        c.ms += 1100
    assert hub.heartbeat_dead  # miss_streak>=3
    hub.on_pong(12.0)  # 复活 → alive 边沿一次
    assert hub.heartbeat_alive
    assert not hub.heartbeat_alive  # 读取即消费
    assert not hub.heartbeat_dead


def test_heartbeat_dead_by_silence_and_ws_down() -> None:
    c = _Clock()
    hub = SignalHub(heartbeat_timeout_s=3.0, placement_provider=_placement, clock=c)
    hub.on_control_ws(True)
    hub.on_pong(5.0)
    c.ms += 3100.0
    assert hub.heartbeat_dead  # 3s 无 pong
    hub2 = SignalHub(placement_provider=_placement, clock=_Clock())
    hub2.on_control_ws(True)
    hub2.on_pong(5.0)
    hub2.on_control_ws(False)
    assert hub2.heartbeat_dead  # 控制 WS 断开
    # 从未连上过不算 dead（初始态）
    hub3 = SignalHub(placement_provider=_placement, clock=_Clock())
    assert not hub3.heartbeat_dead


def test_bw_ewma_from_probe_and_fresh_fallback() -> None:
    hub = SignalHub(placement_provider=_placement, clock=_Clock())
    hub.on_probe(2.1, None, True)
    hub.on_probe(2.3, None, True)
    assert hub.bw_ewma() == pytest.approx(0.3 * 2.3 + 0.7 * 2.1, rel=1e-3)
    assert hub.bw_effective() == hub.bw_ewma()
    hub2 = SignalHub(placement_provider=_placement, clock=_Clock())
    hub2.on_probe(None, 0.8, False)  # 无 fresh burst：passive 是媒体占用量不是容量，不进决策
    assert hub2.bw_effective() is None


def test_backlog_primary_secondary_freshness() -> None:
    c = _Clock()
    hub = SignalHub(placement_provider=_placement, clock=c)
    hub.on_telemetry(make_event("client", "ws.backlog_bytes",
                                {"side": "client", "frames_max": 3, "bytes_max": 300}, clock=c))
    hub.on_telemetry(make_event("server", "ws.backlog_bytes",
                                {"side": "server", "frames_max": 1, "bytes_max": 900}, clock=c))
    assert hub.backlog() == (3, 300)  # 主信号 client 优先（值更大）
    c.ms += 6000
    assert hub.backlog() is None  # 全部过期


def test_snapshot_branch_loads_and_r_bps() -> None:
    c = _Clock()
    pl = _placement()
    hub = SignalHub(placement_provider=lambda: pl, clock=c)
    hub.on_telemetry(make_event("client", "pose.infer_ms", {"infer_ms": 12.0}, branch="pose", clock=c))
    hub.on_telemetry(make_event("server", "pose.infer_ms", {"infer_ms": 6.0}, branch="pose", clock=c))
    snap = hub.snapshot()
    assert snap.branch["pose"].L_local_ms == pytest.approx(12.0)
    assert snap.branch["pose"].L_remote_ms == pytest.approx(6.0)
    assert snap.branch["pose"].R_bps == pytest.approx(5.5e6)  # L0 pose server c2
    assert snap.branch["asr"].R_bps == pytest.approx(0.024e6)
    assert snap.branch["score"].R_bps == 0.0
    # 档位变化 → R_bps 确定性变化（L0→L2）
    pl2 = _placement(pose=("client", "c1"))
    hub2 = SignalHub(placement_provider=lambda: pl2, clock=_Clock())
    assert hub2.snapshot().branch["pose"].R_bps == pytest.approx(0.127e6)
    pl3 = _placement(pose=("client", "c0"))
    hub3 = SignalHub(placement_provider=lambda: pl3, clock=_Clock())
    assert hub3.snapshot().branch["pose"].R_bps == 0.0
    assert pose_r_mbps("server", "c1") == 2.1


def test_fps_rule_source_only_when_pose_local() -> None:
    c = _Clock()
    pl_local = _placement(pose=("client", "c1"))
    hub = SignalHub(placement_provider=lambda: pl_local, clock=c)
    hub.on_telemetry(make_event("client", "pose.fps", {"fps": 12.0, "ewma_fps": 12.0}, clock=c))
    assert hub.fps() == pytest.approx(12.0)
    pl_remote = _placement(pose=("server", "c2"))
    hub2 = SignalHub(placement_provider=lambda: pl_remote, clock=c)
    hub2.on_telemetry(make_event("client", "pose.fps", {"fps": 12.0, "ewma_fps": 12.0}, clock=c))
    assert hub2.fps() is None  # 姿态在 server：fps 规则休眠


def test_rtf_and_laya_streaks() -> None:
    c = _Clock()
    pl = _placement(asr=("client", "zipformer-zh-14M-int8"), score=("client", "rubric"))
    hub = SignalHub(placement_provider=lambda: pl, clock=c)
    for rtf in (0.4, 0.5, 0.6):
        hub.on_telemetry(make_event("client", "asr.rtf",
                                    {"rtf_last": rtf, "rtf_ewma": rtf, "p95": 0.7},
                                    branch="asr", clock=c))
    ewma, p95 = hub.rtf()
    assert ewma == pytest.approx(0.456, abs=1e-6)  # α=0.2 三连：0.4→0.42→0.456
    assert p95 == pytest.approx(0.6)  # 最近秩：{0.4,0.5,0.6} 的 P95 = 0.6
    for ms in (520.0, 540.0, 530.0):  # 连续 3 句超限
        hub.on_telemetry(make_event("client", "score.infer_ms", {"infer_ms": ms, "side": "client"},
                                    branch="score", clock=c))
        c.ms += 500
    _, over, under = hub.laya()
    assert over == 3 and under == 0
    hub.on_telemetry(make_event("client", "score.infer_ms", {"infer_ms": 100.0, "side": "client"},
                                branch="score", clock=c))
    _, over, under = hub.laya()
    assert over == 0 and under == 1


def test_rtt_emit_1s_cadence() -> None:
    c = _Clock()
    hub = SignalHub(placement_provider=_placement, clock=c)
    out: list = []
    hub.attach_emitter(lambda kind, v: out.append((kind, v)))
    hub.on_pong(5.0)
    hub.maybe_emit_rtt(c.ms)
    n0 = len(out)
    hub.maybe_emit_rtt(c.ms + 100)  # <1s 不再发
    assert len(out) == n0
    c.ms += 1000
    hub.maybe_emit_rtt(c.ms + 1001)
    kind, v = out[-1]
    assert kind == "net.rtt_ms"
    assert v["rtt_ctrl_ms"] == 5.0 and v["miss_streak"] == 0


def test_monitored_backend_pose_wrap() -> None:
    tc = TelemetryClient("ws://127.0.0.1:1")

    class FakePose:
        calls = 0

        def estimate(self, frame):
            FakePose.calls += 1
            return object() if frame else None

    fb = FakePose()
    mb = MonitoredBackend(fb, "pose", "client", tc, perf=lambda: 0.0)
    mb.estimate(True)  # kp 非 None → 计数
    assert FakePose.calls == 1
    evs = tc._drain_outq()
    kinds = [e.kind for e in evs]
    assert "pose.infer_ms" in kinds
    assert "pose.fps" in kinds
    fps_ev = next(e for e in evs if e.kind == "pose.fps")
    assert fps_ev.value["fps"] == 1


def test_monitored_backend_asr_and_score_wrap() -> None:
    tc = TelemetryClient("ws://127.0.0.1:1")

    class Chunk:
        pcm_ms = 1000.0

    class T:
        final = True
        text = "hi"

    class FakeASR:
        def transcribe(self, chunk):
            return [T()]

    class FakeScore:
        def score(self, answer, rubric_id):
            return "ok"

    mb_asr = MonitoredBackend(FakeASR(), "asr", "client", tc, perf=lambda: 0.0)
    out = mb_asr.transcribe(Chunk())
    assert out[0].final
    evs = tc._drain_outq()
    rtf_ev = next(e for e in evs if e.kind == "asr.rtf")
    assert rtf_ev.value["rtf_last"] == pytest.approx(0.0)  # perf 恒 0 → infer 0ms / 1000ms
    mb_score = MonitoredBackend(FakeScore(), "score", "server", tc, perf=lambda: 0.0)
    assert mb_score.score("a", "r") == "ok"
    evs = tc._drain_outq()
    sc = next(e for e in evs if e.kind == "score.infer_ms")
    assert sc.value == {"infer_ms": 0.0, "side": "server"}
    with pytest.raises(ValueError):
        MonitoredBackend(FakeScore(), "nope", "client", tc)


def test_r_bps_table() -> None:
    assert r_bps("pose", _placement(pose=("server", "c2"))) == pytest.approx(5.5e6)
    assert r_bps("pose", _placement(pose=("server", "c1"))) == pytest.approx(2.1e6)
    assert r_bps("pose", _placement(pose=("client", "c1"))) == pytest.approx(0.127e6)
    assert r_bps("asr", _placement()) == pytest.approx(0.024e6)
    assert r_bps("score", _placement()) == 0.0
