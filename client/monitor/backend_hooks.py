"""MonitoredBackend — 后端监控包装（装饰器模式）：透传原签名 + 计时遥测（pose.infer_ms/fps、asr.rtf、score.infer_ms）。
包装层不懂业务；warmup/reset 原样透传不计统计。"""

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
        self._sent_audio_ms = 0.0  # 当前句累计音频时长（rtf 分母）
        self._decode_ms = 0.0      # 当前句累计解码耗时（rtf 分子）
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
            self._sent_audio_ms += audio_ms  # 句内音频累计（rtf 分母）
            self._decode_ms += dt_ms         # 句内解码累计（rtf 分子；收口 flush 只补尾）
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
                self._sent_audio_ms = 0.0  # 经 transcribe 的 final：发射后清零防 close 双计
                self._rep.emit("asr.rtf", {
                    "rtf_last": round(rtf, 4),
                    "rtf_ewma": round(self._rtf_ewma.value, 4),
                    "p95": round(p95, 4) if p95 is not None else None,
                }, branch="asr")
        return out

    def close_sentence(self) -> Any:
        """句收口包装：本地引擎的 final 经 close_sentence 产出（transcribe 只出 partial）。
        asr.rtf 口径 = 句内逐块解码耗时累计 / 句内累计音频时长（收口 flush 耗时并入分子）；
        经 transcribe 的 final 路径（历史兼容）发射后各自清零累计，避免双计。"""
        t0 = self._perf()
        out = self._inner.close_sentence()
        self._decode_ms += (self._perf() - t0) * 1000.0
        if getattr(out, "final", False) and self._sent_audio_ms > 0:
            self._rep.emit("asr.rtf", {
                "rtf_last": round(self._decode_ms / self._sent_audio_ms, 4),
                "rtf_ewma": round(self._rtf_ewma.value, 4),
            }, branch="asr")
        self._sent_audio_ms = 0.0
        self._decode_ms = 0.0
        return out

    # ---- score ----

    def score(self, answer: str, rubric_id: str) -> Any:
        t0 = self._perf()
        result = self._inner.score(answer, rubric_id)
        dt_ms = (self._perf() - t0) * 1000.0
        self._rep.emit("score.infer_ms", {"infer_ms": round(dt_ms, 3), "side": self._side},
                       branch="score")
        return result
