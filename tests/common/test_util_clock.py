"""T2 验收：MonoClock 单调性/to_wall、ewma 边界。"""

from __future__ import annotations

import pytest

from common.util.clock import MonoClock, ewma


class _Stepper:
    def __init__(self) -> None:
        self.t = 100.0  # perf_counter 风格任意起点

    def __call__(self) -> float:
        return self.t


def test_mono_clock_monotonic_and_zero_start() -> None:
    step = _Stepper()
    clock = MonoClock(time_fn=step)
    a = clock.now_ms()
    assert a == 0.0  # 进程起点≈0（以构造时刻为原点）
    step.t += 0.05
    b = clock.now_ms()
    assert b == pytest.approx(50.0)


def test_wall_and_offset() -> None:
    step = _Stepper()
    clock = MonoClock(time_fn=step, wall_fn=lambda: 1_700_000_000.0)
    offset = clock.offset_ms()
    assert offset == pytest.approx(1_700_000_000.0 * 1000.0)
    wall = clock.to_wall_ms(250.0)
    assert wall == pytest.approx(1_700_000_000.0 * 1000.0 + 250.0)


def test_offset_frozen_at_construction() -> None:
    step = _Stepper()
    wall_t = {"t": 1.0}
    clock = MonoClock(time_fn=step, wall_fn=lambda: wall_t["t"])
    offset = clock.offset_ms()
    assert offset == pytest.approx(1000.0)  # 构造时 wall - now
    wall_t["t"] += 10.0
    step.t += 1.0
    assert clock.offset_ms() == pytest.approx(offset)  # 冻结，不随 wall 漂移
    assert clock.to_wall_ms(clock.now_ms()) == pytest.approx(clock.now_ms() + offset)
    assert clock.wall_ms() == pytest.approx(11_000.0)  # wall_ms 本身仍为活值


def test_ewma_none_seed() -> None:
    assert ewma(None, 5.0, 0.5) == 5.0


def test_ewma_blend() -> None:
    assert abs(ewma(4.0, 6.0, 0.5) - 5.0) < 1e-9


def test_ewma_alpha_one() -> None:
    assert ewma(4.0, 6.0, 1.0) == 6.0


def test_ewma_alpha_bounds() -> None:
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            ewma(4.0, 6.0, bad)
