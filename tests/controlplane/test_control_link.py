"""回归：ControlLink._on_pong 钟差采样——offset=中位(server_ts−client_send_ts)（server−client 方向），RTT 仍用本端发收差。"""

from __future__ import annotations

import asyncio

import pytest

from client.control.control_link import ControlLink


class _Fsm:
    reason = "EV_PERIODIC"
    epoch = 5
    placement = type("P", (), {"tier": "L0"})()


class _Hub:
    def __init__(self) -> None:
        self.rtts: list[float] = []

    def on_pong(self, rtt: float) -> None:
        self.rtts.append(rtt)


class _Valve:
    def __init__(self) -> None:
        self.pings = 0
        self.link_ups = 0

    def on_ping(self) -> None:
        self.pings += 1

    def on_link_up(self) -> None:
        self.link_ups += 1


class _Executor:
    def __init__(self) -> None:
        self.offsets: list[float] = []

    def set_offset(self, offset_ms: float) -> None:
        self.offsets.append(offset_ms)


class _Clock:
    def __init__(self) -> None:
        self.ms = 1000.0

    def now_ms(self) -> float:
        return self.ms


def _link() -> tuple[ControlLink, _Hub, _Valve, _Executor]:
    hub, valve, ex = _Hub(), _Valve(), _Executor()
    link = ControlLink("ws://127.0.0.1:9300", "t", fsm=_Fsm(), hub=hub, valve=valve,
                       executor=ex, clock=_Clock())
    return link, hub, valve, ex


def test_pong_offset_median_is_server_minus_client() -> None:
    link, hub, valve, ex = _link()
    # 8 个样本：client 在 t=1000+i 发 ping；server ts = client_ts + off（server 领先为正）
    # 含一个 90ms 野点 —— 中位应抑制
    offs = [10.0, 12.0, 11.0, 90.0, 13.0, 10.0, 12.0, 11.0]
    for i, off in enumerate(offs):
        send_ts = 1000.0 + i
        link._clock.ms = send_ts + 5.0  # pong 到达（本端收时刻）
        link._pending_ping = (i + 1, send_ts)
        link._on_pong({"seq": i + 1, "ts": send_ts + off})
    assert len(ex.offsets) == 6  # ≥3 样本起每拍喂
    # sorted(10,10,11,11,12,12,13,90)[4] = 12.0；方向 server − client（野点被中位抑制）
    assert ex.offsets[-1] == pytest.approx(12.0)
    assert valve.pings == 8


def test_rtt_uses_local_send_recv_pair_not_server_ts() -> None:
    """server ts 换钟后不再参与 RTT：rtt = 本端收 − 本端发。"""
    link, hub, _valve, _ex = _link()
    link._pending_ping = (1, 1000.0)
    link._clock.ms = 1030.0
    link._on_pong({"seq": 1, "ts": 999_999.0})  # server 钟（量纲不同也无所谓）
    assert hub.rtts == [pytest.approx(30.0)]


def test_pong_wrong_seq_ignored() -> None:
    link, hub, _valve, ex = _link()
    link._pending_ping = (1, 1000.0)
    link._clock.ms = 1010.0
    link._on_pong({"seq": 2, "ts": 1011.0})
    assert hub.rtts == [] and ex.offsets == []
    assert link._pending_ping == (1, 1000.0)  # 未消费


def test_hello_epoch_uses_executor_truth() -> None:
    """hello epoch 出口 = executor 已生效真相（阀后高段重连不降级）。"""
    link, _hub, _valve, ex = _link()
    ex.epoch = 0x8000_0000 | 43
    assert link._hello()["epoch"] == 0x8000_0000 | 43


def test_next_question_relayed_to_executor():
    """NEXT_QUESTION 命令：loop 线程同步落地执行器，ack 回传 req_id。"""
    hub, valve = _Hub(), _Valve()

    class _QExec:
        def __init__(self):
            self.payloads: list = []

        def on_next_question(self, payload):
            self.payloads.append(payload)
            return {"resp": "ack", "payload": {"rubric_id": "q2", "index": 2, "total": 3}}

    ex = _QExec()
    link = ControlLink("ws://127.0.0.1:9300", "t", fsm=_Fsm(), hub=hub, valve=valve,
                       executor=ex, clock=_Clock())
    sent: list = []

    async def fake_send(ws, msg):
        sent.append(msg)

    link._send = fake_send

    async def go():
        await link._dispatch_command(object(), {"cmd": "NEXT_QUESTION", "req_id": "r7",
                                                "payload": {}})

    asyncio.run(go())
    assert ex.payloads == [{}]
    assert sent == [{"resp": "ack", "payload": {"rubric_id": "q2", "index": 2, "total": 3},
                     "req_id": "r7"}]
