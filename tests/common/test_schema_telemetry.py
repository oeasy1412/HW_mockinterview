"""T3 验收：kind 常量表/正则（含 fault.*）、负 seq、JSON 往返。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from common.schema import TELEMETRY_KINDS, TelemetryEvent


def _ev(**kw) -> TelemetryEvent:
    base = dict(seq=0, ts_ms=1.0, wall_ts_ms=2.0, side="client",
                kind="pose.fps", value=29.5)
    base.update(kw)
    return TelemetryEvent(**base)


def test_kind_table_shape() -> None:
    assert "net.rtt_ms" in TELEMETRY_KINDS
    assert "placement.changed" in TELEMETRY_KINDS
    assert len(TELEMETRY_KINDS) == 11


def test_legal_fixed_kinds() -> None:
    for kind in TELEMETRY_KINDS:
        ev = _ev(kind=kind, value=1.0, branch=None if kind.startswith(("host.", "placement.", "net.")) else "pose")
        assert ev.kind == kind


def test_fault_prefix_open() -> None:
    assert _ev(kind="fault.degrade_l2", value={"n": 1}).kind == "fault.degrade_l2"


def test_illegal_kind_rejected() -> None:
    with pytest.raises(ValidationError):
        _ev(kind="pose.horse_power")
    with pytest.raises(ValidationError):
        _ev(kind="FAULT.X")


def test_negative_seq_rejected() -> None:
    with pytest.raises(ValidationError):
        _ev(seq=-1)


def test_branch_none_allowed_for_host() -> None:
    assert _ev(kind="host.cpu_pct", value=12.5, branch=None).branch is None


def test_dict_value_and_json_roundtrip() -> None:
    ev = _ev(kind="net.bw_probe", value={"mbps": 6.2, "burst_bytes": 16384}, branch=None,
             session_id="s-abc")
    raw = ev.model_dump_json()
    ev2 = TelemetryEvent.model_validate_json(raw)
    assert ev2 == ev
    assert ev2.session_id == "s-abc"


def test_schema_ver_locked() -> None:
    with pytest.raises(ValidationError):
        _ev(schema_ver=2)
