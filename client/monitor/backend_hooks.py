"""MonitoredBackend — 后端监控包装（T6）：透传原签名 + 计时遥测。

- pose: estimate 计时 → pose.infer_ms；Keypoints 输出 1s 滑窗计数 → pose.fps
- asr:  transcribe 计时（pcm_ms 为 RTF 分母）→ asr.rtf {rtf_last, rtf_ewma, p95}
- score: score 计时 → score.infer_ms {infer_ms, side}
包装层不懂业务；warmup/reset 原样透传不计统计。
"""

from __future__ import annotations

import time
from typing import Any

from common.telemetry import Ewma, RateWindow
from .reporter import TelemetryClient

FPS_EMIT_MS = 1000.0


class MonitoredBackend:
    def __init__(self, inner: Any, branch: str, side: str, reporter: TelemetryClient, *,
                 perf: Any = time.perf_counter) -> None:
        if branch not in ("pose", "asr", "score"):
            raise ValueError(f"unknown branch: {branch}")
        self._inner = inner
        self._branch = branch
        self._side = side
        self._rep = reporter
        self._perf = perf
        self._fps_win = RateWindow(window_s=1.0, cap=240)
        self._fps_ewma = Ewma(0.2)
        self._rtf_ewma = Ewma(0.2)
        self._rtf_win = RateWindow(cap=20)
        self._last_fps_emit = 0.0

    # ---- 透传属性 ----

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    # ---- pose ----

    def estimate(self, frame: Any) -> Any:
        t0 = self._perf()
        kp = self._inner.estimate(frame)
        dt_ms = (self._perf() - t0) * 1000.0
        self._rep.emit("pose.infer_ms", {"infer_ms": round(dt_ms, 3)}, branch="pose")
        if kp is not None:
            self._fps_win.push(1.0, self._perf())
            now = self._last_fps_emit
            if now == 0.0 or self._perf() * 1000.0 - now >= FPS_EMIT_MS:
                fps = len(self._fps_win.values(self._perf()))
                self._fps_ewma.update(float(fps))
                self._last_fps_emit = self._perf() * 1000.0
                self._rep.emit("pose.fps", {"fps": fps,
                                            "ewma_fps": round(self._fps_ewma.value, 3)},
                               branch="pose")
        return kp

    # ---- asr ----

    def transcribe(self, chunk: Any) -> list:
        t0 = self._perf()
        out = self._inner.transcribe(chunk)
        dt_ms = (self._perf() - t0) * 1000.0
        audio_ms = float(getattr(chunk, "pcm_ms", 0.0) or 0.0)
        if audio_ms > 0:
            rtf = dt_ms / audio_ms
            self._rtf_ewma.update(rtf)
            self._rtf_win.push(rtf, self._perf())
            p95 = None
            try:
                p95 = self._rtf_win.quantile(0.95)
            except ValueError:
                pass
            has_final = any(getattr(t, "final", False) for t in out)
            if has_final:
                self._rep.emit("asr.rtf", {
                    "rtf_last": round(rtf, 4),
                    "rtf_ewma": round(self._rtf_ewma.value, 4),
                    "p95": round(p95, 4) if p95 is not None else None,
                }, branch="asr")
        return out

    # ---- score ----

    def score(self, answer: str, rubric_id: str) -> Any:
        t0 = self._perf()
        result = self._inner.score(answer, rubric_id)
        dt_ms = (self._perf() - t0) * 1000.0
        self._rep.emit("score.infer_ms", {"infer_ms": round(dt_ms, 3), "side": self._side},
                       branch="score")
        return result
