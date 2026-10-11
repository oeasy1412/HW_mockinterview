"""T3 验收：五消息 JSON 往返、判别联合解析、target 铁律。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from common.schema import (
    AckMsg,
    ForceTierMsg,
    HeartbeatMsg,
    InjectWeakNetMsg,
    Reason,
    SetPlacementMsg,
    dump_control,
    parse_control,
)
from common.schema.placement import Assignment


def test_ack_roundtrip() -> None:
    m = AckMsg(cmd="ACK", epoch=3, ok=True, applied_ms=210.0, detail={"asr": "resubscribed"})
    m2 = parse_control(dump_control(m))
    assert isinstance(m2, AckMsg)
    assert m2 == m


def test_set_placement_roundtrip() -> None:
    m = SetPlacementMsg(
        cmd="SET_PLACEMENT",
        epoch=4,
        patch={"asr": Assignment(side="server", tier="paraformer-large-int8")},
        reason=Reason.EV_BW_UP,
        origin_ts_ms=1000.0,
    )
    m2 = parse_control(dump_control(m))
    assert isinstance(m2, SetPlacementMsg)
    assert m2 == m
    assert m2.patch["asr"].tier == "paraformer-large-int8"


def test_force_and_heartbeat_roundtrip() -> None:
    f = ForceTierMsg(cmd="FORCE_TIER", tier="L3", ttl_s=10.0)
    h = HeartbeatMsg(cmd="HEARTBEAT", ts_ms=42.0)
    assert parse_control(dump_control(f)) == f
    assert parse_control(dump_control(h)) == h


def test_inject_defaults_and_roundtrip() -> None:
    m = InjectWeakNetMsg(cmd="INJECT_WEAK_NET", rate_mbps=1.0)
    assert m.latency_ms == 0.0 and m.loss_pct == 0.0 and m.jitter_ms == 0.0
    assert m.target == "media" and m.ttl_s == 20.0
    assert parse_control(dump_control(m)) == m


def test_unknown_cmd_rejected() -> None:
    with pytest.raises(ValidationError):
        parse_control('{"cmd":"MAGIC","epoch":1}')


def test_missing_discriminator_rejected() -> None:
    with pytest.raises(ValidationError):
        parse_control('{"epoch":1,"ok":true}')


def test_inject_target_control_rejected() -> None:
    with pytest.raises(ValidationError):
        InjectWeakNetMsg(cmd="INJECT_WEAK_NET", rate_mbps=1.0, target="control")  # type: ignore[arg-type]


def test_inject_nonpositive_rate_rejected() -> None:
    with pytest.raises(ValidationError):
        InjectWeakNetMsg(cmd="INJECT_WEAK_NET", rate_mbps=0.0)


def test_reason_serializes_as_value_string() -> None:
    raw = dump_control(SetPlacementMsg(
        cmd="SET_PLACEMENT", epoch=1,
        patch={"score": Assignment(side="client", tier="rubric")},
        reason=Reason.EV_FAILBACK, origin_ts_ms=0.0,
    ))
    assert '"EV_FAILBACK"' in raw  # enum 输出 value 字符串
