"""性能打点助手 —— 基线端到端时延遥测（fault.* 开放前缀 kind）。
启用条件：环境变量 MOCKINTERV_PROFILE=1；未启用时 emit/now_ms 直通返回，
生产路径零开销（不构造 dict、不读钟）。发射走 TelemetryClient.emit 通道；
scene 取 MOCKINTERV_SCENE_NAME（缺省空串）。schema 的 TelemetryEvent 字段冻结
（无数值附注位），故 value 用 dict {"v": 数值, "scene": 场景名} 携带，
聚合端（run_baseline.write_summary）按 v 取数、按 scene 分行。"""

from __future__ import annotations

import os
import time
from typing import Any, Callable


class Profiler:
    """进程级单例（模块尾 `prof`）：setup 注入发射器后，各打点两行内完成。"""

    def __init__(self) -> None:
        self.enabled = os.environ.get("MOCKINTERV_PROFILE") == "1"
        self.scene = os.environ.get("MOCKINTERV_SCENE_NAME", "")
        self._emit: Callable[[str, Any], None] | None = None  # TelemetryClient.emit

    def setup(self, emitter: Callable[[str, Any], None]) -> None:
        """装配缝：app 启动时注入 telemetry.emit；未启用时不注入（保直通）。"""
        if self.enabled:
            self._emit = emitter

    def now_ms(self) -> float:
        """打点用钟：perf_counter 毫秒（仅本进程段内相减，口径=单调毫秒）。"""
        return time.perf_counter() * 1000.0 if self.enabled else 0.0

    def emit(self, kind: str, value: float) -> None:
        """发射一条时延打点；未启用/未装配时直通（生产路径零开销）。"""
        if not self.enabled or self._emit is None:
            return
        self._emit(kind, {"v": round(float(value), 3), "scene": self.scene})


prof = Profiler()  # 进程级单例：client 各模块 import 即用
