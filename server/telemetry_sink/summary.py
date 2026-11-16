"""SummaryAggregator — 30s 滚动窗 summary.csv（冻结 17 列，窗滚动或 close() 落盘）。
定位 = live/console 视图；报告数字一律以 raw telemetry.jsonl 为准。
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from common.schema.telemetry import TelemetryEvent

SUMMARY_COLUMNS: tuple[str, ...] = (
    "window_start", "n", "rtt_p50_ms", "rtt_p95_ms", "data_rtt_p50_ms", "bw_mean_mbps",
    "fps_p50", "rtf_mean", "laya_p95_ms", "applied_ms_min", "applied_ms_median",
    "applied_ms_max", "switch_count", "epoch_last", "uplink_sent_mbps_mean",
    "n_epoch_reject", "dropped_msgs",
)


def _pctl(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, int(q * len(s) + 0.999) - 1))
    return s[idx]


class _Win:
    __slots__ = ("rtt", "data_rtt", "bw", "fps", "rtf", "laya", "applied", "switches",
                 "epoch_last", "uplink", "epoch_rejects", "n")

    def __init__(self) -> None:
        self.rtt: list[float] = []
        self.data_rtt: list[float] = []
        self.bw: list[float] = []
        self.fps: list[float] = []
        self.rtf: list[float] = []
        self.laya: list[float] = []
        self.applied: list[float] = []
        self.switches = 0
        self.epoch_last = 0
        self.uplink: list[float] = []
        self.epoch_rejects = 0
        self.n = 0


class SummaryAggregator:
    def __init__(self, results_dir: str | Path, window_s: float = 30.0,
                 dropped_provider: Callable[[], int] | None = None) -> None:
        self._dir = Path(results_dir)
        self._window_s = window_s
        self._dropped_provider = dropped_provider
        self._win = _Win()
        self._start_ms: float | None = None
        self._start_wall_ms: float | None = None
        self._fh = None
        self._writer: csv.writer | None = None

    def _ensure_file(self) -> None:
        if self._fh is None:
            self._dir.mkdir(parents=True, exist_ok=True)
            new = not (self._dir / "summary.csv").exists()
            self._fh = (self._dir / "summary.csv").open("a", newline="", encoding="utf-8")
            self._writer = csv.writer(self._fh)
            if new:
                self._writer.writerow(SUMMARY_COLUMNS)
                self._fh.flush()

    def on_event(self, ev: TelemetryEvent) -> None:
        self._ensure_file()
        w = self._win
        if self._start_ms is None:
            self._start_ms = ev.ts_ms
            self._start_wall_ms = ev.wall_ts_ms  # 窗起点取墙钟（ts_ms 是进程内单调钟，不可 fromtimestamp）
        if ev.ts_ms - self._start_ms >= self._window_s * 1000.0:
            self._rotate()
        v = ev.value
        w.n += 1
        if ev.kind == "net.rtt_ms" and isinstance(v, dict):
            if (x := v.get("rtt_ctrl_ms")) is not None:
                w.rtt.append(float(x))
            if (x := v.get("rtt_data_ms")) is not None:
                w.data_rtt.append(float(x))
        elif ev.kind == "net.bw_probe" and isinstance(v, dict):
            if (x := v.get("ewma_mbps")) is not None:  # 带宽未测得=None：跳过采样
                w.bw.append(float(x))
        elif ev.kind == "pose.fps" and isinstance(v, dict):
            w.fps.append(float(v.get("fps", 0.0)))
        elif ev.kind == "asr.rtf" and isinstance(v, dict):
            w.rtf.append(float(v.get("rtf_ewma", v.get("rtf_last", 0.0))))
        elif ev.kind == "score.infer_ms" and isinstance(v, dict):
            w.laya.append(float(v.get("infer_ms", 0.0)))
        elif ev.kind == "placement.changed" and isinstance(v, dict):
            ms = v.get("applied_ms")
            if v.get("ok", True) and ms is not None:
                w.applied.append(float(ms))
                w.switches += 1
                w.epoch_last = int(v.get("epoch", w.epoch_last))
            else:
                w.epoch_rejects += 1
        elif ev.kind == "host.net_bps":
            w.uplink.append(float(v) if isinstance(v, (int, float)) else float(v.get("value", 0.0)))

    def _rotate(self) -> None:
        w = self._win
        assert self._writer is not None
        start = self._start_wall_ms if self._start_wall_ms is not None else \
            (self._start_ms if self._start_ms is not None else 0.0)
        ws = datetime.fromtimestamp(start / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        med = _pctl(w.applied, 0.5)
        self._writer.writerow([
            ws, w.n,
            round(_pctl(w.rtt, 0.5), 3), round(_pctl(w.rtt, 0.95), 3),
            round(_pctl(w.data_rtt, 0.5), 3),
            round(sum(w.bw) / len(w.bw), 4) if w.bw else 0.0,
            round(_pctl(w.fps, 0.5), 2),
            round(sum(w.rtf) / len(w.rtf), 4) if w.rtf else 0.0,
            round(_pctl(w.laya, 0.95), 2),
            round(min(w.applied), 1) if w.applied else 0.0,
            round(med, 1) if w.applied else 0.0,
            round(max(w.applied), 1) if w.applied else 0.0,
            w.switches, w.epoch_last,
            round(sum(w.uplink) / len(w.uplink) / 1e6, 4) if w.uplink else 0.0,
            w.epoch_rejects,
            self._dropped_provider() if self._dropped_provider else 0,
        ])
        self._fh.flush()
        self._win = _Win()
        self._start_ms = None
        self._start_wall_ms = None

    def close(self) -> None:
        if self._fh is not None:
            if self._win.n:
                self._rotate()
            self._fh.close()
            self._fh = None
            self._writer = None
