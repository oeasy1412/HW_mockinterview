"""遥测事件构造与采样聚合原语（03 计划 §2.2）。

线模型 TelemetryEvent 属 common.schema.telemetry（PlanContracts 冻结）；本模块只提供
make_event / Ewma / RateWindow，纯函数无 IO。

kind 适配（schema 冻结的既成约束）：schema kind 正则只放行 11 个固定 kind + `fault.*`
开放前缀，而计划 §7.1 的控制台审计 kind（decider.state/exec.ack/cmd.received 等）不在
其中。WIRE_KIND_ALIASES 把计划 kind 映射为合法线上 kind（fault.<snake>），make_event
对外仍接受计划名——消费端（控制台日志路由）按同一张表反向还原。
"""

from __future__ import annotations

import time
from typing import Any

from common.schema.telemetry import TelemetryEvent
from common.util.clock import MonoClock

# 计划 §7.1 kind → schema 合法线上 kind（fault.* 开放前缀是冻结 schema 留的唯一扩展位）
WIRE_KIND_ALIASES: dict[str, str] = {
    "decider.state": "fault.decider_state",
    "decider.event": "fault.decider_event",
    "exec.ack": "fault.exec_ack",
    "exec.ack.timeout": "fault.exec_ack_timeout",
    "exec.fail": "fault.exec_fail",
    "cmd.received": "fault.cmd_received",
}


def wire_kind(kind: str) -> str:
    """计划 kind → 线上 kind；不在注册表/别名表 → ValueError（T1 验收④）。"""
    k = WIRE_KIND_ALIASES.get(kind, kind)
    if not TelemetryEvent.is_valid_kind(k):
        raise ValueError(f"unknown telemetry kind: {kind!r}")
    return k


def make_event(
    side: str,
    kind: str,
    value: float | dict[str, Any],
    branch: str | None = None,
    *,
    seq: int = 0,
    session_id: str | None = None,
    clock: MonoClock | None = None,
) -> TelemetryEvent:
    """统一构造：附单调 ts_ms 与墙钟 wall_ts_ms；kind 经别名表映射后按 schema 校验。"""
    if clock is None:
        ts_ms = time.perf_counter() * 1000.0
        wall_ts_ms = time.time() * 1000.0
    else:
        ts_ms = clock.now_ms()
        wall_ts_ms = clock.wall_ms()
    return TelemetryEvent(
        seq=seq,
        ts_ms=ts_ms,
        wall_ts_ms=wall_ts_ms,
        side=side,  # type: ignore[argtype]
        branch=branch,  # type: ignore[argtype]
        kind=wire_kind(kind),
        value=value,
        session_id=session_id,
    )


class Ewma:
    """六信号共用平滑器：ewma = α·x + (1-α)·prev；首样本直接播种。"""

    def __init__(self, alpha: float) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._alpha = alpha
        self._value: float | None = None

    def update(self, x: float) -> float:
        self._value = x if self._value is None else self._alpha * x + (1.0 - self._alpha) * self._value
        return self._value

    @property
    def value(self) -> float | None:
        return self._value

    def reset(self) -> None:
        self._value = None


class RateWindow:
    """滑窗计数与分位：window_s 给定则按时间滑窗（fps=1s 滑窗），否则按 cap 截断
    （asr P95=最近 20 句）。push(x, t_s)；count()；quantile(q) 最近秩法。"""

    def __init__(self, window_s: float | None = None, cap: int = 20) -> None:
        if cap <= 0:
            raise ValueError(f"cap must be > 0, got {cap}")
        self._window_s = window_s
        self._cap = cap
        self._samples: list[tuple[float, float]] = []  # (t_s, x) 按时间升序

    def push(self, x: float, t_s: float) -> None:
        self._samples.append((t_s, x))
        if len(self._samples) > self._cap:
            del self._samples[: len(self._samples) - self._cap]

    def _prune(self, now_s: float) -> None:
        if self._window_s is not None:
            cut = now_s - self._window_s
            self._samples = [(t, x) for (t, x) in self._samples if t >= cut]

    def count(self, now_s: float | None = None) -> int:
        if now_s is not None:
            self._prune(now_s)
        return len(self._samples)

    def values(self, now_s: float | None = None) -> list[float]:
        if now_s is not None:
            self._prune(now_s)
        return [x for _, x in self._samples]

    def quantile(self, q: float, now_s: float | None = None) -> float:
        """最近秩分位：idx = max(0, ceil(q·n)-1)；空窗 → ValueError。"""
        if not (0.0 < q <= 1.0):
            raise ValueError(f"q must be in (0, 1], got {q}")
        vals = sorted(self.values(now_s))
        if not vals:
            raise ValueError("quantile of empty window")
        import math

        idx = max(0, math.ceil(q * len(vals)) - 1)
        return vals[idx]
