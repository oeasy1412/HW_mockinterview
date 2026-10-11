"""共享 fixture：可步进 FakeClock + 合成 BGR 帧（免读真实图片）。"""

from __future__ import annotations

import numpy as np
import pytest

from common.util.clock import MonoClock


class FakeClock:
    """手动步进时钟：零真实 sleep 覆盖时间维度。"""

    def __init__(self) -> None:
        self._t = 0.0
        self._clock = MonoClock(time_fn=self, wall_fn=lambda: 1_700_000_000.0 + self._t)

    def __call__(self) -> float:
        return self._t

    def advance(self, seconds: float) -> None:
        self._t += seconds

    @property
    def raw(self) -> float:
        return self._t

    def now_ms(self) -> float:
        return self._clock.now_ms()

    def wall_ms(self) -> float:
        return self._clock.wall_ms()


@pytest.fixture()
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture()
def mono_clock() -> FakeClock:
    """计划命名口径：mono_clock = 可手动步进的单调时钟。"""
    return FakeClock()


@pytest.fixture()
def synth_frame_bgr() -> np.ndarray:
    """240 行合成 BGR 帧：渐变背景 + 矩形 + 亮块（确定性，免真实图片）。"""
    h, w = 240, 320
    rows = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    frame = np.repeat(rows, w, axis=1)  # 竖直渐变单通道
    frame = np.stack([frame, frame, frame], axis=-1)  # BGR 三通道
    frame[40:120, 60:200] = (0, 0, 255)  # 红色矩形（BGR）
    frame[150:200, 220:300] = (255, 255, 255)  # 白色亮块
    return frame
